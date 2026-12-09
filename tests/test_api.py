"""Tests de l'API REST : vrai chatbot et vrai index (échantillon), LLM et reconstruction factices, sans réseau."""

import threading
from datetime import date

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda

from api import DEFAULT_TODAY, MAX_SESSIONS, create_app, index_info, upstream_status
from chatbot import EventChatbot, EventVerdict, SearchRequest, Triage
from vector_store import build_vector_store

TOKEN = "secret"


class UpstreamError(Exception):
    """Erreur renvoyée par l'API du LLM, comme celles des SDK groq et mistralai (attribut status_code)."""

    def __init__(self, status_code):
        super().__init__(f"Status {status_code}")
        self.status_code = status_code


@pytest.fixture
def store(dataset):
    _, chunks = dataset
    return build_vector_store(chunks, DeterministicFakeEmbedding(size=64), kind="flat")


class Factory:
    """Fabrique de chatbots : extraction et tri factices, réponse qui répète la question reçue."""

    def __init__(self, error=None):
        self.error, self.todays, self.stores, self.prompts = error, [], [], []

    def extract(self, prompt):
        if self.error:
            raise self.error
        return SearchRequest(query="concert")

    def reply(self, prompt):
        self.prompts.append(prompt.to_string())
        return "Voici un concert."

    def __call__(self, store, today):
        self.todays.append(today)
        self.stores.append(store)
        triager = RunnableLambda(lambda p: Triage(verdicts=[EventVerdict(number=2, keep=False, reason="hors sujet")]))
        return EventChatbot(store, llm=RunnableLambda(self.reply), extractor=RunnableLambda(self.extract),
                            triager=triager, today=today)


class Builder:
    """Reconstruction factice : renvoie `store`, ou lève `error` ; `gate` permet de la bloquer en cours de route."""

    def __init__(self, store, error=None, gate=None):
        self.store, self.error, self.gate, self.requests = store, error, gate, []

    def __call__(self, request, progress):
        self.requests.append(request)
        progress("collecte")
        if self.gate is not None:
            self.gate.wait(5)
        if self.error:
            raise self.error
        progress("vectorisation")
        return self.store, index_info(self.store, "data/live", "live", {"built_at": "2026-12-04T10:00:00+00:00"})


def make_client(store, factory=None, builder=None, admin_token=TOKEN, loaded=True):
    info = index_info(store, "data/snapshot", "snapshot") if loaded else index_info(None, "", "none")
    app = create_app(bot_factory=factory or Factory(), admin_token=admin_token,
                     index_loader=lambda: (store if loaded else None, info),
                     index_builder=builder or Builder(store))
    return TestClient(app)


@pytest.fixture
def factory():
    return Factory()


@pytest.fixture
def client(store, factory):
    with make_client(store, factory) as client:  # « with » : exécute le démarrage (lifespan)
        yield client


def wait_for_rebuild(client):
    client.app.state.rebuild["thread"].join(5)
    return client.get("/rebuild/status").json()


# --- /health, /ask, /sessions ---

def test_health(client, store):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["default_today"] == DEFAULT_TODAY.isoformat() and body["sessions"] == 0
    assert body["index"]["source"] == "snapshot" and body["indexed_passages"] == store.index.ntotal
    assert body["rebuild"] == "idle"


def test_ask(client, factory):
    response = client.post("/ask", json={"question": "Un concert ?", "today": "2026-03-01"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Voici un concert."
    assert body["criteria"] == ["période : à partir du 01/03/2026"]
    assert len(body["session_id"]) == 32
    first, second = body["events"][:2]
    assert first["kept"] and first["reason"] == "pas de verdict : gardé"
    assert not second["kept"] and second["reason"] == "hors sujet"
    assert first["dates"].startswith(("le ", "du ")) and "2026" in first["dates"]
    assert factory.todays == [date(2026, 3, 1)]


def test_default_today(client, factory):
    client.post("/ask", json={"question": "Un concert ?"})
    assert factory.todays == [DEFAULT_TODAY]


def test_follow_up_question_uses_the_same_conversation(client, factory):
    session_id = client.post("/ask", json={"question": "Un concert de jazz"}).json()["session_id"]
    response = client.post("/ask", json={"question": "Et à Montpellier ?", "session_id": session_id})
    assert response.json()["session_id"] == session_id
    assert len(factory.todays) == 1                 # un seul chatbot pour la conversation
    assert "Un concert de jazz" in factory.prompts[1]  # la 1re question est dans l'historique
    other = client.post("/ask", json={"question": "Un atelier"}).json()["session_id"]
    assert other != session_id and len(factory.todays) == 2


def test_unknown_session(client):
    assert client.post("/ask", json={"question": "x", "session_id": "inconnue"}).status_code == 404


def test_end_session(client):
    session_id = client.post("/ask", json={"question": "Un concert"}).json()["session_id"]
    assert client.delete(f"/sessions/{session_id}").status_code == 204
    assert client.post("/ask", json={"question": "Et demain ?", "session_id": session_id}).status_code == 404
    assert client.delete(f"/sessions/{session_id}").status_code == 404


def test_oldest_sessions_are_forgotten(client):
    first = client.post("/ask", json={"question": "Q0"}).json()["session_id"]
    for i in range(MAX_SESSIONS):
        client.post("/ask", json={"question": f"Q{i + 1}"})
    assert client.get("/health").json()["sessions"] == MAX_SESSIONS
    assert client.post("/ask", json={"question": "x", "session_id": first}).status_code == 404


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "x" * 501}, {"question": "x", "today": "hier"}])
def test_invalid_request(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


@pytest.mark.parametrize("status, message", [
    (429, "Quota du service LLM atteint"),
    (402, "Service LLM indisponible (erreur 402)"),
])
def test_llm_errors_become_503(store, status, message):
    with make_client(store, Factory(error=UpstreamError(status))) as client:
        response = client.post("/ask", json={"question": "Un concert ?"})
    assert response.status_code == 503
    assert response.json()["detail"].startswith(message)
    assert (response.headers.get("retry-after") == "60") == (status == 429)


def test_other_errors_are_not_disguised(store):
    app = create_app(bot_factory=Factory(error=RuntimeError("bug")), admin_token=TOKEN,
                     index_loader=lambda: (store, index_info(store, "x", "snapshot")), index_builder=Builder(store))
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post("/ask", json={"question": "Un concert ?"}).status_code == 500


def test_upstream_status():
    class Response:
        status_code = 429

    class HttpxLikeError(Exception):
        response = Response()

    assert upstream_status(HttpxLikeError()) == 429
    assert upstream_status(UpstreamError(402)) == 402
    assert upstream_status(RuntimeError()) is None


def test_no_index_yet(store):
    """Premier déploiement sans données : l'API démarre, et /ask demande de construire l'index."""
    with make_client(store, loaded=False) as client:
        assert client.get("/health").json()["index"]["source"] == "none"
        response = client.post("/ask", json={"question": "Un concert ?"})
    assert response.status_code == 503 and "POST /rebuild" in response.json()["detail"]


# --- /rebuild ---

def test_rebuild_replaces_the_served_index(store, dataset):
    _, chunks = dataset
    new_store = build_vector_store(chunks[:2], DeterministicFakeEmbedding(size=64), kind="flat")
    factory, builder = Factory(), Builder(new_store)
    with make_client(store, factory, builder) as client:
        old_session = client.post("/ask", json={"question": "Un concert"}).json()["session_id"]
        response = client.post("/rebuild", json={"start": "2026-12-01", "limit": 50}, headers={"X-Admin-Token": TOKEN})
        assert response.status_code == 202 and response.json()["status"] in ("running", "succeeded")
        status = wait_for_rebuild(client)
        assert status["status"] == "succeeded" and status["error"] is None
        assert status["result"]["source"] == "live" and status["result"]["passages"] == 2
        assert builder.requests[0].start == date(2026, 12, 1) and builder.requests[0].limit == 50

        health = client.get("/health").json()
        assert health["index"]["source"] == "live" and health["indexed_passages"] == 2
        assert health["default_today"] == date.today().isoformat()  # index vivant : la vraie date du jour

        client.post("/ask", json={"question": "Un concert"})
        assert factory.stores == [store, new_store]  # nouvelle conversation : nouvel index
        assert client.post("/ask", json={"question": "Et demain ?", "session_id": old_session}).status_code == 200


def test_failed_rebuild_keeps_the_old_index(store):
    with make_client(store, builder=Builder(store, error=ValueError("Aucun événement à indexer"))) as client:
        assert client.post("/rebuild", headers={"X-Admin-Token": TOKEN}).status_code == 202
        status = wait_for_rebuild(client)
        assert status["status"] == "failed" and "Aucun événement à indexer" in status["error"]
        assert client.get("/health").json()["index"]["source"] == "snapshot"
        assert client.post("/ask", json={"question": "Un concert ?"}).status_code == 200


def test_only_one_rebuild_at_a_time(store):
    gate = threading.Event()
    with make_client(store, builder=Builder(store, gate=gate)) as client:
        assert client.post("/rebuild", headers={"X-Admin-Token": TOKEN}).status_code == 202
        assert client.get("/rebuild/status").json()["status"] == "running"
        assert client.post("/rebuild", headers={"X-Admin-Token": TOKEN}).status_code == 409
        assert client.post("/ask", json={"question": "Un concert ?"}).status_code == 200  # l'API reste disponible
        gate.set()
        assert wait_for_rebuild(client)["status"] == "succeeded"


@pytest.mark.parametrize("headers, expected", [({}, 403), ({"X-Admin-Token": "faux"}, 403)])
def test_rebuild_requires_the_admin_token(client, headers, expected):
    assert client.post("/rebuild", headers=headers).status_code == expected
    assert client.get("/rebuild/status").json()["status"] == "idle"


def test_rebuild_disabled_without_admin_token(store):
    with make_client(store, admin_token="") as client:
        response = client.post("/rebuild", headers={"X-Admin-Token": ""})
    assert response.status_code == 503 and "ADMIN_TOKEN" in response.json()["detail"]


@pytest.mark.parametrize("payload", [{"start": "2026-12-10", "end": "2026-12-01"}, {"limit": 0}, {"start": "demain"}])
def test_invalid_rebuild_request(client, payload):
    assert client.post("/rebuild", json=payload, headers={"X-Admin-Token": TOKEN}).status_code == 422


def test_starts_without_groq_key(store, monkeypatch):
    """Sans clé (intégration continue, premier déploiement), l'API démarre et /ask explique ce qui manque."""
    import api

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(api, "load_dotenv", lambda *args, **kwargs: None)  # ne pas relire le .env local
    app = create_app(admin_token=TOKEN, index_loader=lambda: (store, index_info(store, "x", "snapshot")),
                     index_builder=Builder(store))
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        response = client.post("/ask", json={"question": "Un concert ?"})
        assert response.status_code == 503 and "GROQ_API_KEY" in response.json()["detail"]
        assert client.get("/health").json()["sessions"] == 0


def test_swagger_examples_are_valid_requests(client):
    """L'exemple proposé par /docs doit fonctionner tel quel : pas de session_id fictif (« string » -> 404)."""
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    ask_example = schemas["AskRequest"]["examples"][0]
    assert "session_id" not in ask_example
    assert client.post("/ask", json=ask_example).status_code == 200
    assert schemas["RebuildRequest"]["examples"][0] == {"limit": 300}
