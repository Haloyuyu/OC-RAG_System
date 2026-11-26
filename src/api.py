"""API REST du chatbot : POST /ask pose une question, GET /health indique l'état du service.

Lancement, depuis la racine du projet :
    uvicorn api:app --app-dir src
puis http://127.0.0.1:8000/docs pour la documentation interactive (Swagger).
"""

import os
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from chatbot import CHAT_MODEL, EventChatbot, chat_llm, event_period

ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = Path(os.environ.get("INDEX_PATH", ROOT / "data" / "faiss_index"))
EMBEDDINGS_CACHE = Path(os.environ.get("EMBEDDINGS_CACHE", ROOT / "data" / "embeddings_cache.sqlite"))
# L'index est un instantané (octobre 2025 - octobre 2026) : par défaut, on se place à la date du jeu de test.
DEFAULT_TODAY = date.fromisoformat(os.environ.get("DEFAULT_TODAY", "2026-03-13"))
MAX_SESSIONS = 100  # conversations gardées en mémoire ; au-delà, la plus ancienne est oubliée


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500, examples=["Que faire à Toulouse ce week-end ?"])
    session_id: str | None = Field(None, description=(
        "Identifiant de conversation renvoyé par une réponse précédente : permet les questions de suivi "
        "(« Et à Montpellier ? »). Absent : nouvelle conversation."))
    today: date | None = Field(None, description=f"Date du jour simulée. Par défaut : {DEFAULT_TODAY}.")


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


def upstream_status(exc):
    """Code HTTP d'une erreur renvoyée par l'API Mistral (client httpx ou SDK mistralai), sinon None."""
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) or getattr(exc, "status_code", None)


def create_app(bot_factory=None):
    """`bot_factory(today)` fabrique un chatbot par conversation. Absent : l'index et le LLM sont chargés au
    démarrage du serveur (pas à l'import), et toutes les conversations partagent le même LLM, donc le même
    limiteur de débit : le quota Mistral est respecté quel que soit le nombre d'utilisateurs."""
    state = {"index_size": None}
    sessions = OrderedDict()  # session_id -> (chatbot, verrou de la conversation)
    sessions_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        if bot_factory is not None:
            state["factory"] = bot_factory
        else:
            from dotenv import load_dotenv

            from mistral_embeddings import mistral_embeddings
            from vector_store import load_vector_store

            load_dotenv(ROOT / ".env")
            store = load_vector_store(str(INDEX_PATH), mistral_embeddings(str(EMBEDDINGS_CACHE)))
            llm = chat_llm()
            state["factory"] = lambda today: EventChatbot(store, llm=llm, today=today)
            state["index_size"] = store.index.ntotal
        yield
        sessions.clear()

    app = FastAPI(
        title="Chatbot des événements en Occitanie",
        version="0.1.0",
        description=(
            "Pose une question en français sur les événements culturels et de loisirs en Occitanie. "
            "Le chatbot extrait les critères (lieu, période), cherche dans l'index FAISS des événements "
            "OpenAgenda, trie les résultats et rédige la réponse avec Mistral."),
        lifespan=lifespan,
    )

    @app.get("/health")
    def health():
        return {"status": "ok", "model": CHAT_MODEL, "indexed_passages": state["index_size"],
                "default_today": DEFAULT_TODAY.isoformat(), "sessions": len(sessions)}

    def session(session_id, today):
        with sessions_lock:
            if session_id is None:
                session_id = uuid.uuid4().hex
                sessions[session_id] = (state["factory"](today), threading.Lock())
                while len(sessions) > MAX_SESSIONS:
                    sessions.popitem(last=False)
            elif session_id not in sessions:
                raise HTTPException(404, "Conversation inconnue ou expirée : omettez session_id pour en commencer une.")
            sessions.move_to_end(session_id)
            return session_id, *sessions[session_id]

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest):
        # fonction synchrone : FastAPI l'exécute dans un thread, le serveur reste disponible pendant l'appel au LLM
        today = body.today or DEFAULT_TODAY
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
                    raise HTTPException(503, "Quota du service Mistral atteint : réessayez dans une minute.",
                                        headers={"Retry-After": "60"}) from exc
                raise HTTPException(503, f"Service Mistral indisponible (erreur {status}) : vérifiez la clé "
                                         "et l'abonnement.") from exc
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

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
