"""API REST du chatbot.

- POST /ask : pose une question (conversation suivie avec `session_id`) ;
- POST /rebuild : reconstruit l'index depuis OpenAgenda, en arrière-plan (jeton d'administration) ;
- GET /rebuild/status : avancement de la reconstruction ;
- GET /health : état du service ; DELETE /sessions/{id} : termine une conversation.

Lancement, depuis la racine du projet :
    uvicorn api:app --app-dir src
puis http://127.0.0.1:8000/docs pour la documentation interactive (Swagger).

Deux index : l'instantané d'évaluation (`INDEX_PATH`, octobre 2025 - octobre 2026, jamais modifié par l'API)
et l'index « vivant » (`LIVE_INDEX_PATH`), écrit par POST /rebuild. Au démarrage, l'API sert l'index vivant s'il
existe, sinon l'instantané.
"""

import hmac
import os
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from chatbot import CHAT_MODEL, EventChatbot, chat_llm, event_period

ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = Path(os.environ.get("INDEX_PATH", ROOT / "data" / "faiss_index_e5"))
LIVE_INDEX_PATH = Path(os.environ.get("LIVE_INDEX_PATH", ROOT / "data" / "faiss_index_live"))
EMBEDDINGS_CACHE = Path(os.environ.get("EMBEDDINGS_CACHE", ROOT / "data" / "embeddings_e5.sqlite"))
# L'instantané couvre octobre 2025 - octobre 2026 : avec lui, on se place par défaut à la date du jeu de test.
# Avec un index reconstruit, la date par défaut est la vraie date du jour.
DEFAULT_TODAY = date.fromisoformat(os.environ.get("DEFAULT_TODAY", "2026-03-13"))
MAX_SESSIONS = 100  # conversations gardées en mémoire ; au-delà, la plus ancienne est oubliée
MAX_REBUILD_EVENTS = 100_000


# --- Schémas ---

class AskRequest(BaseModel):
    # exemple affiché par Swagger : sans session_id (sinon il propose "string", une conversation inconnue -> 404)
    model_config = ConfigDict(json_schema_extra={"examples": [{"question": "Que faire à Toulouse ce week-end ?"}]})

    question: str = Field(min_length=1, max_length=500, examples=["Que faire à Toulouse ce week-end ?"])
    session_id: str | None = Field(None, description=(
        "Identifiant de conversation renvoyé par une réponse précédente : permet les questions de suivi "
        "(« Et à Montpellier ? »). Absent : nouvelle conversation."))
    today: date | None = Field(None, description=(
        f"Date du jour simulée. Par défaut : {DEFAULT_TODAY} avec l'instantané d'évaluation, la vraie date du "
        "jour avec un index reconstruit (voir GET /health)."))


class EventOut(BaseModel):
    uid: str
    title: str
    dates: str = Field(description="Dates exactes, en toutes lettres.")
    city: str | None
    location: str | None
    url: str | None
    score: float = Field(description="Similarité cosinus avec la demande.")
    kept: bool = Field(description="Gardé au tri et présenté dans la réponse.")
    reason: str | None = Field(description="Raison du tri.")


class AskResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    criteria: list[str] = Field(description="Critères de recherche appliqués (lieu, période).")
    events: list[EventOut] = Field(description="Événements trouvés par la recherche, gardés ou écartés au tri.")
    seconds: float


class RebuildRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"limit": 300}]})  # démonstration en ~2 minutes

    start: date | None = Field(None, description="Début de la fenêtre de collecte. Par défaut : aujourd'hui.")
    end: date | None = Field(None, description="Fin de la fenêtre. Par défaut : un an après le début.")
    limit: int | None = Field(None, ge=1, le=MAX_REBUILD_EVENTS, description=(
        "Nombre maximal d'événements collectés. Utile pour une démonstration : la vectorisation complète "
        "(~30 000 événements) prend environ 2 heures sur processeur, hors passages déjà en cache."))

    @model_validator(mode="after")
    def check_window(self):
        if self.start and self.end and self.end < self.start:
            raise ValueError("end doit être postérieure ou égale à start")
        return self


class RebuildStatus(BaseModel):
    status: Literal["idle", "running", "succeeded", "failed"]
    step: str | None = Field(None, description="Étape en cours : collecte, nettoyage, découpage, vectorisation, "
                                                "vérification, enregistrement.")
    started_at: str | None = None
    finished_at: str | None = None
    seconds: float | None = None
    request: RebuildRequest | None = None
    result: dict | None = Field(None, description="Manifeste du nouvel index : fenêtre, événements, passages…")
    error: str | None = None


def upstream_status(exc):
    """Code HTTP d'une erreur renvoyée par l'API du LLM (client Groq, httpx ou SDK mistralai), sinon None."""
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) or getattr(exc, "status_code", None)


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --- Chargement et reconstruction de l'index (remplacés dans les tests) ---

def index_info(store, path, source, manifest=None):
    manifest = manifest or {}
    return {"source": source, "path": str(path), "passages": store.index.ntotal if store else 0,
            "built_at": manifest.get("built_at"), "window": manifest.get("window")}


def default_loader(embeddings):
    """Index vivant s'il existe, sinon l'instantané d'évaluation, sinon aucun (POST /rebuild le construira)."""
    from index_builder import load_index

    for path, source in [(LIVE_INDEX_PATH, "live"), (INDEX_PATH, "snapshot")]:
        if (path / "index.faiss").exists():
            store, manifest = load_index(path, embeddings)
            return store, index_info(store, path, source, manifest)
    return None, index_info(None, LIVE_INDEX_PATH, "none")


def default_builder(embeddings):
    from index_builder import build_index

    def build(request, progress):
        store, manifest = build_index(LIVE_INDEX_PATH, embeddings, start=request.start, end=request.end,
                                      limit=request.limit, progress=progress)
        return store, index_info(store, LIVE_INDEX_PATH, "live", manifest)
    return build


# --- Application ---

def default_bot_factory():
    """Chatbots partageant le LLM Groq. Sans GROQ_API_KEY, l'API démarre quand même (/health, /rebuild) et /ask
    répond 503 : c'est le cas de l'intégration continue, et d'un premier déploiement avant la configuration."""
    if not os.environ.get("GROQ_API_KEY"):
        def missing_key(store, today):
            raise HTTPException(503, "Clé GROQ_API_KEY absente : ajoutez-la au fichier .env, puis redémarrez l'API.")
        return missing_key
    llm = chat_llm()
    return lambda store, today: EventChatbot(store, llm=llm, today=today)


def create_app(bot_factory=None, index_loader=None, index_builder=None, admin_token=None):
    """Fabrique l'application. Les paramètres servent aux tests :

    - `bot_factory(store, today)` fabrique le chatbot d'une conversation ;
    - `index_loader()` renvoie (store ou None, infos de l'index) au démarrage ;
    - `index_builder(requête, progress)` reconstruit l'index et renvoie (store, infos) ;
    - `admin_token` protège POST /rebuild (par défaut : variable d'environnement ADMIN_TOKEN ; absent, la
      reconstruction est désactivée).

    Sans eux, le modèle d'embeddings, l'index et le LLM sont chargés au démarrage du serveur (pas à l'import).
    Toutes les conversations partagent le même LLM, donc le même limiteur de débit : le quota est respecté quel
    que soit le nombre d'utilisateurs.
    """
    # jeton vide = pas de jeton : la reconstruction reste désactivée
    admin_token = (admin_token if admin_token is not None else os.environ.get("ADMIN_TOKEN")) or None
    state = {"store": None, "index": index_info(None, "", "none")}
    state_lock = threading.Lock()  # protège le remplacement de l'index servi
    sessions = OrderedDict()  # session_id -> (chatbot, verrou de la conversation)
    sessions_lock = threading.Lock()
    rebuild = {"status": RebuildStatus(status="idle"), "thread": None}
    rebuild_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        loader, builder, factory = index_loader, index_builder, bot_factory
        if loader is None or builder is None or factory is None:
            load_dotenv(ROOT / ".env")
        if loader is None or builder is None:
            from local_embeddings import local_embeddings

            embeddings = local_embeddings(str(EMBEDDINGS_CACHE))
            loader = loader or (lambda: default_loader(embeddings))
            builder = builder or default_builder(embeddings)
        state["factory"], state["builder"] = factory or default_bot_factory(), builder
        state["store"], state["index"] = loader()
        yield
        sessions.clear()

    app = FastAPI(
        title="Chatbot des événements en Occitanie",
        version="1.0.0",
        description=(
            "Pose une question en français sur les événements culturels et de loisirs en Occitanie. "
            "Le chatbot extrait les critères (lieu, période), cherche dans l'index FAISS des événements "
            "OpenAgenda, trie les résultats et rédige la réponse avec un LLM (Groq). "
            "POST /rebuild reconstruit l'index depuis OpenAgenda."),
        lifespan=lifespan,
    )
    app.state.rebuild = rebuild  # accès au thread de reconstruction (tests)

    def default_today():
        return date.today() if state["index"]["source"] == "live" else DEFAULT_TODAY

    @app.get("/health")
    def health():
        return {"status": "ok", "model": CHAT_MODEL, "indexed_passages": state["index"]["passages"],
                "index": state["index"], "default_today": default_today().isoformat(),
                "sessions": len(sessions), "rebuild": rebuild["status"].status}

    # --- /ask ---

    def session(session_id, today):
        with sessions_lock:
            if session_id is None:
                with state_lock:
                    store = state["store"]
                if store is None:
                    raise HTTPException(503, "Aucun index chargé : construisez-le avec POST /rebuild.")
                session_id = uuid.uuid4().hex
                sessions[session_id] = (state["factory"](store, today), threading.Lock())
                while len(sessions) > MAX_SESSIONS:
                    sessions.popitem(last=False)
            elif session_id not in sessions:
                raise HTTPException(404, "Conversation inconnue ou expirée : omettez session_id pour en commencer une.")
            sessions.move_to_end(session_id)
            return session_id, *sessions[session_id]

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest):
        # fonction synchrone : FastAPI l'exécute dans un thread, le serveur reste disponible pendant l'appel au LLM
        today = body.today or default_today()
        session_id, bot, lock = session(body.session_id, today)
        with lock:  # deux questions de la même conversation ne se mélangent pas dans l'historique
            bot.today = today
            start = time.perf_counter()
            try:
                answer = bot.ask(body.question)
            except Exception as exc:
                status = upstream_status(exc)
                if status is None:
                    raise
                if status == 429:
                    raise HTTPException(503, "Quota du service LLM atteint : réessayez dans une minute.",
                                        headers={"Retry-After": "60"}) from exc
                raise HTTPException(503, f"Service LLM indisponible (erreur {status}) : vérifiez la clé "
                                         "d'API.") from exc
        verdicts = answer.verdicts
        events = [EventOut(uid=doc.metadata["uid"], title=doc.metadata["title"], dates=event_period(doc.metadata),
                           city=doc.metadata.get("city"), location=doc.metadata.get("location_name"),
                           url=doc.metadata.get("url"), score=round(float(score), 4),
                           kept=verdicts.get(doc.metadata["uid"], (True, None))[0],
                           reason=verdicts.get(doc.metadata["uid"], (True, None))[1])
                  for doc, score in answer.events]
        return AskResponse(session_id=session_id, question=body.question, answer=answer.text,
                           criteria=answer.criteria, events=events,
                           seconds=round(time.perf_counter() - start, 1))

    @app.delete("/sessions/{session_id}", status_code=204)
    def end_session(session_id: str):
        with sessions_lock:
            if sessions.pop(session_id, None) is None:
                raise HTTPException(404, "Conversation inconnue ou expirée.")

    # --- /rebuild ---

    def run_rebuild(request):
        started = time.perf_counter()

        def progress(step):
            rebuild["status"] = rebuild["status"].model_copy(update={"step": step})

        try:
            store, info = state["builder"](request, progress)
        except Exception as exc:  # l'index servi reste l'ancien
            traceback.print_exc()
            rebuild["status"] = rebuild["status"].model_copy(update={
                "status": "failed", "finished_at": now_iso(), "seconds": round(time.perf_counter() - started, 1),
                "error": f"{type(exc).__name__} : {exc}"[:1000]})
            return
        with state_lock:  # les nouvelles conversations utilisent le nouvel index ; les conversations en cours
            state["store"], state["index"] = store, info  # gardent le leur jusqu'à leur fin
        rebuild["status"] = rebuild["status"].model_copy(update={
            "status": "succeeded", "step": None, "finished_at": now_iso(),
            "seconds": round(time.perf_counter() - started, 1), "result": info})

    @app.post("/rebuild", response_model=RebuildStatus, status_code=202)
    def start_rebuild(body: RebuildRequest | None = None,
                      x_admin_token: str | None = Header(None, description="Jeton d'administration (ADMIN_TOKEN).")):
        """Reconstruit l'index depuis OpenAgenda, en arrière-plan : collecte, nettoyage, découpage, vectorisation
        (les passages déjà vectorisés viennent du cache), vérification, enregistrement. L'API continue de répondre
        avec l'ancien index, puis bascule sur le nouveau. Suivi : GET /rebuild/status."""
        if admin_token is None:
            raise HTTPException(503, "Reconstruction désactivée : définissez la variable d'environnement ADMIN_TOKEN.")
        if x_admin_token is None or not hmac.compare_digest(x_admin_token, admin_token):
            raise HTTPException(403, "Jeton d'administration absent ou invalide (en-tête X-Admin-Token).")
        body = body or RebuildRequest()
        with rebuild_lock:
            if rebuild["status"].status == "running":
                raise HTTPException(409, "Une reconstruction est déjà en cours : suivez-la avec GET /rebuild/status.")
            rebuild["status"] = RebuildStatus(status="running", step="en attente", started_at=now_iso(), request=body)
            thread = threading.Thread(target=run_rebuild, args=(body,), name="rebuild", daemon=True)
            rebuild["thread"] = thread
            thread.start()
        return rebuild["status"]

    @app.get("/rebuild/status", response_model=RebuildStatus)
    def rebuild_status():
        return rebuild["status"]

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
