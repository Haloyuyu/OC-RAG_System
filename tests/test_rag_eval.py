"""Tests de l'évaluation de la chaîne RAG, sans appel à l'API."""

import json
import math
from datetime import date

import pandas as pd
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from chatbot import EventChatbot, SearchRequest
from rag_eval import (
    EXTRA_CASES,
    answer_events,
    build_cases,
    cited_uids,
    evaluated_question,
    extraction_report,
    generation_scores,
    run_cases,
)
from retrieval_eval import TestQuery as EvalQuery  # alias : pytest prendrait « Test… » pour une classe de tests
from vector_store import build_vector_store


@pytest.fixture
def store(dataset):
    _, chunks = dataset
    return build_vector_store(chunks, DeterministicFakeEmbedding(size=64), kind="flat")


def query(id, **constraints):
    return EvalQuery(id=id, type="t", question=f"question {id}", theme="x", expected="x", pool_keywords="x",
                     **constraints)


class CountingFactory:
    """Fabrique de chatbots factices : critères fixes, réponse qui cite le lien du 1er événement."""

    def __init__(self, store):
        self.store, self.calls, self.questions = store, 0, []

    def reply(self, prompt):
        text = prompt.to_string()
        self.questions.append(text)
        return "Voici : https://openagenda.com/e/1"

    def __call__(self, today):
        self.calls += 1
        extractor = RunnableLambda(lambda prompt: SearchRequest(query="concert"))
        return EventChatbot(self.store, llm=RunnableLambda(self.reply), extractor=extractor, today=today)


def test_chain_version_is_stable_across_processes():
    """Sinon le cache des réponses ne serait jamais relu : chaque relance rappellerait le LLM."""
    import subprocess
    import sys

    code = "from rag_eval import chain_version; print(chain_version())"
    runs = {subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True,
                           cwd="src", check=True).stdout.strip() for _ in range(2)}
    assert len(runs) == 1 and len(runs.pop()) == 12


def test_build_cases():
    cases = build_cases([query("Q01"), query("Q02")], "2026-03-13")
    assert [c["id"] for c in cases] == ["Q01", "Q02"] + [c["id"] for c in EXTRA_CASES]
    assert cases[0] == {"id": "Q01", "type": "t", "today": "2026-03-13", "turns": ["question Q01"]}
    trap = next(c for c in cases if c["id"] == "Q02-piège")
    assert trap["today"] == "2026-03-01"  # date propre au cas conservée
    assert next(c for c in cases if c["id"] == "Q01-suivi")["today"] == "2026-03-13"


class TestRunCases:
    CASES = [{"id": "A", "type": "t", "today": "2026-03-01", "turns": ["Un concert ?"]},
             {"id": "B", "type": "t", "today": "2026-03-01", "turns": ["Un concert ?", "Et à Nîmes ?"]}]

    def test_records_and_cache(self, store, tmp_path):
        factory, path = CountingFactory(store), tmp_path / "answers.json"
        records = run_cases(self.CASES, path, factory, version="v1")
        assert factory.calls == 2
        assert records[0]["answer"] == "Voici : https://openagenda.com/e/1"
        assert records[0]["request"]["query"] == "concert"
        assert records[0]["events"][0]["context"].startswith("[1]\n")
        assert len(json.loads(path.read_text(encoding="utf-8"))) == 2

        again = run_cases(self.CASES, path, factory, version="v1")
        assert factory.calls == 2 and again == records  # tout vient du cache
        run_cases(self.CASES[:1], path, factory, version="v2")
        assert factory.calls == 3  # prompts modifiés : nouvelle réponse

    def test_multi_turn_keeps_history_and_last_answer(self, store, tmp_path):
        factory = CountingFactory(store)
        record = run_cases(self.CASES[1:], tmp_path / "a.json", factory, version="v1")[0]
        assert record["turns"] == ["Un concert ?", "Et à Nîmes ?"]
        assert factory.calls == 1                 # un seul chatbot pour les deux questions
        assert "Un concert ?" in factory.questions[1]  # la 1re question est dans l'historique de la 2e


def test_extraction_report():
    queries = [query("Q1", city="Toulouse", period=("2026-03-14T00:00:00+01:00", "2026-03-15T23:59:59+01:00")),
               query("Q2", near={"label": "Montpellier", "lat": 0, "lon": 0, "radius_km": 20}),
               query("Q3", departments=["Ariège", "Lot"]),
               query("Q4")]
    records = [
        {"id": "Q1", "turns": ["?"], "request": {"city": "TOULOUSE", "start_date": "2026-03-14", "end_date": "2026-03-15"}},
        {"id": "Q2", "turns": ["?"], "request": {"near_city": "Montpellier"}},  # rayon par défaut = 20 km
        {"id": "Q3", "turns": ["?"], "request": {"departments": ["Lot", "Ariège", "Aude"]}},
        {"id": "Q4", "turns": ["?"], "request": {"departments": ["Ariège", "Aude", "Aveyron", "Gard", "Gers",
                                                                 "Haute-Garonne", "Hautes-Pyrénées", "Hérault", "Lot",
                                                                 "Lozère", "Pyrénées-Orientales", "Tarn",
                                                                 "Tarn-et-Garonne"]}},
        {"id": "Q1-suivi", "turns": ["?", "?"], "request": {}},  # pas une requête du jeu de test : ignorée
    ]
    report = extraction_report(records, queries)
    assert list(report.index) == ["Q1", "Q2", "Q3", "Q4"]
    assert report.loc["Q1", "lieu correct"] and report.loc["Q1", "période correcte"]
    assert report.loc["Q2", "lieu correct"] and report.loc["Q2", "période correcte"]
    assert not report.loc["Q3", "lieu correct"]   # un département en trop
    assert report.loc["Q4", "lieu correct"]       # toute l'Occitanie = aucune restriction


def record(answer, events, turns=("?",), id="Q1"):
    return {"id": id, "turns": list(turns), "answer": answer, "request": {"query": "requête autonome"},
            "type": "t", "events": events}


def test_cited_uids_by_link_or_title():
    events = [{"uid": "1", "title": "Concert de jazz au jardin", "url": "https://x/1"},
              {"uid": "2", "title": "Grande dégustation des vins", "url": "https://x/2"},
              {"uid": "3", "title": "Atelier", "url": "https://x/3"},   # titre trop court pour être reconnu seul
              {"uid": "4", "title": "Exposition Soulages", "url": None}]
    text = "**Concert de jazz au jardin** ... https://x/2 ... un atelier ..."
    assert cited_uids(record(text, events)) == {"1", "2"}


def test_answer_events_with_human_grades():
    events = [{"uid": "a", "title": "Concert de jazz au jardin", "city": "Toulouse", "url": "https://x/a"},
              {"uid": "b", "title": "Autre événement du jour", "city": "Albi", "url": "https://x/b"}]
    records = [record("https://x/a", events, id="Q1"), record("https://x/a", events, turns=("?", "?"), id="Q1-suivi")]
    annotations = pd.DataFrame({"query_id": ["Q1", "Q1"], "uid": ["a", "b"],
                                "pertinence": pd.array([2, 0], dtype="Int64")})
    table = answer_events(records, annotations)
    q1 = table[table["cas"] == "Q1"].set_index("titre")
    assert q1.loc["Concert de jazz au jardin", "cité"] and q1.loc["Concert de jazz au jardin", "note humaine"] == 2
    assert not q1.loc["Autre événement du jour", "cité"] and q1.loc["Autre événement du jour", "note humaine"] == 0
    assert table[table["cas"] == "Q1-suivi"]["note humaine"].isna().all()  # autre question : notes non applicables


def test_evaluated_question():
    assert evaluated_question(record("x", [], turns=["Un concert ?"])) == "Un concert ?"
    assert evaluated_question(record("x", [], turns=["Un concert ?", "Et à Nîmes ?"])) == "requête autonome"


def test_generation_scores():
    class FakeJudge:
        def score(self, metric, question, answer, contexts):
            return None if metric == "faithfulness" and not contexts else {"faithfulness": 0.8, "answer_relevancy": 0.9}[metric]

    records = [record("https://x/1", [{"uid": "1", "title": "t", "url": "https://x/1", "context": "c"}], id="A"),
               record("Rien trouvé", [], id="B")]
    scores = generation_scores(records, FakeJudge())
    assert scores.loc["A", "faithfulness"] == 0.8 and scores.loc["A", "événements cités"] == 1
    assert math.isnan(scores.loc["B", "faithfulness"]) and scores.loc["B", "answer_relevancy"] == 0.9


class TestAnswerJudge:
    class FakeMetric:
        def __init__(self, value):
            self.value, self.calls = value, 0

        async def single_turn_ascore(self, sample):
            self.calls += 1
            if isinstance(self.value, Exception):
                raise self.value
            return self.value

    @pytest.fixture
    def judge(self, tmp_path):
        from ragas_judge import AnswerJudge

        judge = AnswerJudge(tmp_path / "scores.json", DeterministicFakeEmbedding(size=8),
                            llm=FakeListChatModel(responses=["{}"]))
        judge.metrics = {"faithfulness": self.FakeMetric(0.5), "answer_relevancy": self.FakeMetric(ValueError())}
        return judge

    def test_cached(self, judge, tmp_path):
        assert judge.score("faithfulness", "q", "r", ["c"]) == 0.5
        assert judge.score("faithfulness", "q", "r", ["c"]) == 0.5
        assert judge.metrics["faithfulness"].calls == 1
        assert list(json.loads((tmp_path / "scores.json").read_text()).values()) == [0.5]

    def test_no_context_no_faithfulness(self, judge):
        assert judge.score("faithfulness", "q", "Rien trouvé", []) is None
        assert judge.metrics["faithfulness"].calls == 0

    def test_failure_is_not_cached(self, judge):
        assert judge.score("answer_relevancy", "q", "r", ["c"]) is None
        assert judge.failures == 1 and judge.cache == {}
