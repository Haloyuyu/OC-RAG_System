"""Tests de l'évaluation de la chaîne RAG, sans appel à l'API."""

import json
import math
from datetime import date

import pandas as pd
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from chatbot import EventChatbot, EventVerdict, SearchRequest, Triage
from rag_eval import (
    EXTRA_CASES,
    answer_constraint_checks,
    answer_events,
    build_cases,
    cited_uids,
    date_errors,
    evaluated_question,
    expected_query,
    extraction_report,
    generation_scores,
    run_cases,
    written_dates,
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
        triager = RunnableLambda(lambda prompt: Triage(verdicts=[EventVerdict(number=2, keep=False, reason="hors sujet")]))
        return EventChatbot(self.store, llm=RunnableLambda(self.reply), extractor=extractor, triager=triager,
                            today=today)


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
        assert records[0]["events"][0]["kept"] and records[0]["events"][0]["reason"] == "pas de verdict : gardé"
        assert not records[0]["events"][1]["kept"] and records[0]["events"][1]["reason"] == "hors sujet"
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


def test_faithfulness_is_judged_on_kept_events_only():
    seen = []

    class SpyJudge:
        def score(self, metric, question, answer, contexts):
            seen.append(contexts)
            return 1.0

    events = [{"uid": "1", "title": "t", "url": None, "context": "gardé", "kept": True},
              {"uid": "2", "title": "t", "url": None, "context": "écarté", "kept": False}]
    generation_scores([record("réponse", events)], SpyJudge())
    assert seen[0] == ["gardé"]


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

    def test_cached_only_reads_the_cache_without_calling_the_judge(self, judge, tmp_path):
        from ragas_judge import AnswerJudge

        judge.score("faithfulness", "q", "r", ["c"])  # mis en cache
        reader = AnswerJudge(tmp_path / "scores.json", DeterministicFakeEmbedding(size=8), cached_only=True)
        assert reader.score("faithfulness", "q", "r", ["c"]) == 0.5
        assert reader.score("faithfulness", "q", "autre réponse", ["c"]) is None
        assert reader.failures == 1

    def test_failure_is_not_cached(self, judge):
        assert judge.score("answer_relevancy", "q", "r", ["c"]) is None
        assert judge.failures == 1 and judge.cache == {}


class TestAnswerConstraints:
    @pytest.fixture
    def events(self):
        return pd.DataFrame({
            "uid": ["a", "b", "c"], "title": ["Concert jazz", "Atelier emploi", "Vieux concert"],
            "city": ["Toulouse", "Pérols", "Toulouse"], "department": ["Haute-Garonne", "Hérault", "Haute-Garonne"],
            "latitude": [43.6, 43.56, 43.6], "longitude": [1.44, 3.95, 1.44],
            "start": ["2026-03-14T19:00:00+00:00", "2026-05-20T08:00:00+00:00", "2025-11-15T19:00:00+00:00"],
            "end": ["2026-03-14T22:00:00+00:00", "2026-05-20T10:00:00+00:00", "2025-11-15T22:00:00+00:00"],
        }).set_index("uid", drop=False)

    def test_cited_events_are_checked_against_expected_constraints(self, events):
        queries = [query("Q1", city="Toulouse"), query("Q2")]
        records = [
            {"id": "Q1", "today": "2026-03-13", "answer": "https://x/a https://x/b",
             "events": [{"uid": "a", "title": "Concert jazz", "url": "https://x/a"},
                        {"uid": "b", "title": "Atelier emploi", "url": "https://x/b"}]},
            {"id": "Q2", "today": "2026-03-13", "answer": "https://x/c",
             "events": [{"uid": "c", "title": "Vieux concert", "url": "https://x/c"}]},
        ]
        annotations = pd.DataFrame({"query_id": ["Q1", "Q1"], "uid": ["a", "b"],
                                    "pertinence": pd.array([2, 0], dtype="Int64")})
        checks = answer_constraint_checks(records, events, queries, annotations, extra=[]).set_index("uid")
        assert checks.loc["a", "géographique"] and not checks.loc["b", "géographique"]  # Pérols ≠ Toulouse
        assert checks.loc["a", "thématique"] and not checks.loc["b", "thématique"]
        assert checks.loc["a", "temporelle"]          # sans période demandée : pas encore terminé ?
        assert not checks.loc["c", "temporelle"]      # terminé en novembre 2025
        assert checks.loc["c", "thématique"] is None  # pas annoté

    def test_extra_case_inherits_and_overrides_constraints(self):
        extra = [{"id": "Q1-suivi", "based_on": "Q1", "constraints": {"city": "Nîmes"}}]
        q = expected_query("Q1-suivi", [query("Q1", departments=["Gard"])], extra)
        assert q.id == "Q1-suivi" and q.city == "Nîmes" and q.departments == ["Gard"]
        assert expected_query("inconnu", [query("Q1")], extra) is None


class TestWrittenDates:
    def test_parse(self):
        text = "Samedi 14 et dimanche 15 mars, puis le vendredi 1er mai 2026 et « 18 - 20 septembre »."
        assert written_dates(text) == [("samedi", 14, 3, None), ("dimanche", 15, 3, None), ("vendredi", 1, 5, 2026)]

    @staticmethod
    def record(answer, *periods):
        return {"answer": answer,
                "events": [{"context": f"[1]\nTitre : x\nPériode exacte : du {a} au {b}"} for a, b in periods]}

    def test_correct_weekday(self):
        assert date_errors(self.record("Samedi 14 et dimanche 15 mars", ("04/03/2026", "02/08/2026"))) == []

    def test_wrong_weekday_is_reported_once(self):
        record = self.record("Samedi 15 mars… Samedi 15 mars", ("04/03/2026", "02/08/2026"))
        assert date_errors(record) == ["« samedi 15 mars » : c'est un dimanche 15/03/2026"]

    def test_year_taken_from_event_periods(self):
        # le samedi 15 mars existe en 2025, mais aucun événement fourni n'a lieu en 2025
        assert date_errors(self.record("samedi 15 mars", ("17/12/2025", "31/12/2026"), ("04/03/2026", "02/08/2026")))
        assert date_errors(self.record("samedi 13 décembre", ("01/12/2025", "31/12/2025"))) == []
