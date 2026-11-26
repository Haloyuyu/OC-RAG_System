"""Tests de l'API REST : vrai chatbot et vrai index (échantillon), LLM factice, sans appel à Mistral."""

from datetime import date

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda

from api import DEFAULT_TODAY, MAX_SESSIONS, create_app, upstream_status
from chatbot import EventChatbot, EventVerdict, SearchRequest, Triage
from vector_store import build_vector_store


class UpstreamError(Exception):
    """Erreur renvoyée par l'API Mistral, comme celle du SDK mistralai (attribut status_code)."""

    def __init__(self, status_code):
        super().__init__(f"Status {status_code}")
        self.status_code = status_code


@pytest.fixture
def store(dataset):
    _, chunks = dataset
    return build_vector_store(chunks, DeterministicFakeEmbedding(size=64), kind="flat")


class Factory:
    """Fabrique de chatbots : extraction et tri factices, réponse qui répète la question reçue."""

    def __init__(self, store, error=None):
        self.store, self.error, self.todays, self.prompts = store, error, [], []

    def extract(self, prompt):
        if self.error:
            raise self.error
        return SearchRequest(query="concert")

    def reply(self, prompt):
        self.prompts.append(prompt.to_string())
        return "Voici un concert."

    def __call__(self, today):
        self.todays.append(today)
        triager = RunnableLambda(lambda p: Triage(verdicts=[EventVerdict(number=2, keep=False, reason="hors sujet")]))
        return EventChatbot(self.store, llm=RunnableLambda(self.reply), extractor=RunnableLambda(self.extract),
                            triager=triager, today=today)


@pytest.fixture
def factory(store):
    return Factory(store)


@pytest.fixture
def client(factory):
    with TestClient(create_app(bot_factory=factory)) as client:  # « with » : exécute le démarrage (lifespan)
        yield client


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["default_today"] == DEFAULT_TODAY.isoformat() and body["sessions"] == 0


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
    (429, "Quota du service Mistral atteint"),
    (402, "Service Mistral indisponible (erreur 402)"),
])
def test_mistral_errors_become_503(store, status, message):
    with TestClient(create_app(bot_factory=Factory(store, error=UpstreamError(status)))) as client:
        response = client.post("/ask", json={"question": "Un concert ?"})
    assert response.status_code == 503
    assert response.json()["detail"].startswith(message)
    assert (response.headers.get("retry-after") == "60") == (status == 429)


def test_other_errors_are_not_disguised(store):
    app = create_app(bot_factory=Factory(store, error=RuntimeError("bug")))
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
