"""Tests de l'évaluation de la recherche : jeu de requêtes, pool, annotations, contraintes, métriques."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from retrieval_eval import (
    TestQuery,
    agreement,
    average_precision,
    build_pool,
    check_constraints,
    constraint_checks,
    constraint_summary,
    event_card,
    event_table,
    graded_agreement,
    keyword_candidates,
    keyword_judge,
    load_queries,
    metrics_by_k,
    ragas_grade,
    read_annotations,
    retrieval_metrics,
    run_searches,
    write_annotation_sheet,
)
from vector_store import build_vector_store

QUERIES_PATH = Path(__file__).parent.parent / "evaluation" / "queries.yaml"

TestQuery.__test__ = False  # nom commençant par "Test" : ce n'est pas une classe de tests pytest


@pytest.fixture
def store(raw_sample):
    from chunking import build_chunks
    from open_agenda import prepare_events

    events, _ = prepare_events(raw_sample)
    return build_vector_store(build_chunks(events), DeterministicFakeEmbedding(size=32))


@pytest.fixture
def events(store):
    return event_table(store)


@pytest.fixture
def queries():
    return [
        TestQuery(id="J", type="thématique", question="Concert de jazz", theme="jazz",
                  expected="Des concerts de jazz.", pool_keywords="jazz"),
        TestQuery(id="G", type="combinée", question="Festival dans le Gard en décembre", theme="festival",
                  expected="Des festivals dans le Gard.", pool_keywords="festival",
                  departments=["Gard"], period=("2025-12-01", "2025-12-31T23:59:59")),
    ]


class TestQuerySet:
    def test_real_query_file(self):
        reference_date, queries = load_queries(QUERIES_PATH)
        assert reference_date == "2026-03-13"
        assert len(queries) >= 10
        assert len({q.id for q in queries}) == len(queries)
        assert {"thématique", "géographique", "temporelle", "combinée", "sans réponse"} <= {q.type for q in queries}

    def test_known_errors_are_included(self):
        _, queries = load_queries(QUERIES_PATH)
        assert sum(q.known_error is not None for q in queries) == 2

    def test_constraints_become_filters(self):
        _, queries = load_queries(QUERIES_PATH)
        by_id = {q.id: q for q in queries}
        assert by_id["Q03"].filters() == {
            "department": ["Gard"], "start": "2025-12-01", "end": "2025-12-31T23:59:59",
        }
        assert by_id["Q04"].filters() == {"near": (43.6108, 3.8767, 20)}
        assert by_id["Q01"].filters() == {}

    def test_constraints_text(self, queries):
        assert queries[1].constraints_text() == (
            "thème : festival | département : Gard | période : 2025-12-01 au 2025-12-31"
        )


class TestEvents:
    def test_one_row_per_event_with_full_text(self, events):
        assert events.index.is_unique
        festival = events.loc["7"]
        assert "Phrase numéro 0 " in festival["text"] and "Phrase numéro 59 " in festival["text"]

    def test_event_card(self, events):
        card = event_card(events.loc["1"].to_dict())
        assert card.startswith("Titre : Concert de jazz\nDates : Samedi 14 mars, 20h00 (du 2026-03-14 au 2026-03-14)")
        assert "Lieu : Jardin des Plantes, Toulouse, Haute-Garonne" in card
        assert "Âge : 6" in card
        assert "nan" not in card.lower()


class TestPool:
    def test_run_searches_both_modes(self, store, queries):
        runs = run_searches(store, queries, k=2)
        assert set(runs["mode"]) == {"A", "B"}
        assert (runs.groupby(["query_id", "mode"]).size() <= 2).all()

    def test_mode_a_applies_filters(self, store, queries):
        runs = run_searches(store, queries, k=5)
        assert set(runs[(runs.query_id == "G") & (runs["mode"] == "A")]["uid"]) == {"7"}

    def test_keyword_candidates_ranked_by_matches(self, events, queries):
        # "jazz" est dans les mots-clés de 3 événements, et aussi dans le titre du n°1 ;
        # à égalité, le plus tôt d'abord (n°7 en décembre 2025, n°2 en mars 2026)
        assert keyword_candidates(events, queries[0]) == ["1", "7", "2"]
        assert keyword_candidates(events, queries[0], n=1) == ["1"]

    def test_keyword_candidates_respect_constraints(self, events, queries):
        assert keyword_candidates(events, queries[1]) == ["7"]  # seul festival du Gard en décembre

    def test_pool_is_a_union_without_duplicates(self, store, events, queries):
        runs = run_searches(store, queries, k=3)
        pool = build_pool(runs, events, queries)
        assert not pool.duplicated(["query_id", "uid"]).any()
        assert set(zip(runs.query_id, runs.uid)) <= set(zip(pool.query_id, pool.uid))
        jazz = pool[(pool.query_id == "J") & (pool.uid == "1")].iloc[0]
        assert "mots-clés" in jazz["sources"]


class TestAnnotationSheet:
    def test_roundtrip(self, store, events, queries, tmp_path):
        pool = build_pool(run_searches(store, queries, k=2), events, queries)
        sheet = write_annotation_sheet(pool, events, queries, tmp_path / "a.csv")
        assert "rank" not in sheet and "sources" not in sheet  # annotation à l'aveugle
        sheet["pertinence"] = 2
        sheet.to_csv(tmp_path / "a.csv", sep=";", index=False, encoding="utf-8-sig")
        annotations = read_annotations(tmp_path / "a.csv")
        assert len(annotations) == len(pool) and (annotations["pertinence"] == 2).all()

    @pytest.mark.parametrize("sep", [";", ","])
    def test_sheet_resaved_with_another_separator(self, tmp_path, sep):
        """Un tableur peut réenregistrer la fiche avec des virgules ; les textes contiennent les deux."""
        pd.DataFrame({
            "query_id": ["Q08"], "question": ["Une activité gratuite"], "uid": ["47346372"],
            "extrait": ["Ateliers ; jeux, goûter"], "pertinence": [2], "commentaire": ["ok, gratuit ; enfants"],
        }).to_csv(tmp_path / "a.csv", sep=sep, index=False, encoding="utf-8-sig")
        annotations = read_annotations(tmp_path / "a.csv")
        assert annotations.loc[0, "pertinence"] == 2
        assert annotations.loc[0, "commentaire"] == "ok, gratuit ; enfants"

    def test_invalid_relevance_is_rejected(self, tmp_path):
        pd.DataFrame({"query_id": ["Q01"], "uid": ["1"], "pertinence": [3], "commentaire": [""]}).to_csv(
            tmp_path / "a.csv", sep=";", index=False, encoding="utf-8-sig")
        with pytest.raises(ValueError, match="0, 1 ou 2"):
            read_annotations(tmp_path / "a.csv")

    def test_empty_relevance_is_allowed(self, tmp_path):
        pd.DataFrame({"query_id": ["Q01", "Q01"], "uid": ["1", "2"], "pertinence": [2, None],
                      "commentaire": ["", ""]}).to_csv(tmp_path / "a.csv", sep=";", index=False, encoding="utf-8-sig")
        assert read_annotations(tmp_path / "a.csv")["pertinence"].isna().sum() == 1


class TestConstraints:
    meta = {"city": "Nîmes", "department": "Gard", "latitude": 43.837, "longitude": 4.360,
            "start": "2025-12-05T19:00:00+00:00", "end": "2025-12-07T22:00:00+00:00"}

    def query(self, **constraints):
        return TestQuery(id="X", type="t", question="q", theme="t", expected="e", pool_keywords="x", **constraints)

    def test_no_constraint(self):
        assert check_constraints(self.meta, self.query()) == {"géographique": None, "temporelle": None}

    @pytest.mark.parametrize("constraints, expected", [
        ({"city": "nîmes"}, True), ({"city": "Alès"}, False),
        ({"departments": ["Gard", "Lot"]}, True), ({"departments": ["Lot"]}, False),
        ({"near": {"label": "Nîmes", "lat": 43.84, "lon": 4.36, "radius_km": 5}}, True),
        ({"near": {"label": "Montpellier", "lat": 43.61, "lon": 3.88, "radius_km": 20}}, False),
    ])
    def test_geographic(self, constraints, expected):
        assert check_constraints(self.meta, self.query(**constraints))["géographique"] is expected

    def test_geographic_without_coordinates(self):
        meta = {**self.meta, "latitude": np.nan, "longitude": np.nan}
        q = self.query(near={"label": "Nîmes", "lat": 43.84, "lon": 4.36, "radius_km": 5})
        assert not check_constraints(meta, q)["géographique"]

    @pytest.mark.parametrize("period, expected", [
        (("2025-12-06", "2025-12-06T23:59"), True), (("2025-12-08", "2025-12-31"), False),
    ])
    def test_temporal(self, period, expected):
        assert check_constraints(self.meta, self.query(period=period))["temporelle"] is expected

    def test_summary_by_mode(self, store, events, queries):
        checks = constraint_checks(run_searches(store, queries, k=5), events, queries)
        summary = constraint_summary(checks)
        assert summary.loc["géographique", "A — question + filtres"] == 1.0
        assert summary.loc["temporelle", "A — question + filtres"] == 1.0


class TestMetrics:
    @pytest.mark.parametrize("binary, expected", [
        ([1, 1, 1], 1.0), ([0, 0, 0], 0.0), ([1, 0, 0], 1.0), ([0, 1, 0], 0.5), ([1, 0, 1], (1 + 2 / 3) / 2),
    ])
    def test_average_precision(self, binary, expected):
        assert average_precision(binary) == pytest.approx(expected)

    @pytest.fixture
    def runs(self):
        return pd.DataFrame({"query_id": ["J"] * 3, "mode": ["A"] * 3, "rank": [1, 2, 3],
                             "uid": ["a", "b", "c"], "score": [0.9, 0.8, 0.7]})

    def annotations(self, a, b, c, extra=None):
        rows = [("J", "a", a), ("J", "b", b), ("J", "c", c)] + ([("J", "d", extra)] if extra is not None else [])
        return pd.DataFrame(rows, columns=["query_id", "uid", "pertinence"]).astype({"pertinence": "Int64"})

    def test_perfect_ranking(self, runs, queries):
        m = retrieval_metrics(runs, self.annotations(2, 2, 1), queries, k=3).loc[("J", "A")]
        assert m["précision@3 stricte"] == pytest.approx(2 / 3)
        assert m["précision@3 large"] == 1.0
        assert m["nDCG@3"] == pytest.approx(1.0)
        assert m["RR"] == 1.0

    def test_bad_ranking(self, runs, queries):
        m = retrieval_metrics(runs, self.annotations(0, 1, 2), queries, k=3).loc[("J", "A")]
        assert m["nDCG@3"] < 1
        assert m["RR"] == pytest.approx(1 / 3)

    def test_missed_relevant_event_lowers_ndcg(self, runs, queries):
        """Un événement pertinent du pool que le système n'a pas retourné pénalise le nDCG."""
        m = retrieval_metrics(runs, self.annotations(2, 2, 0, extra=2), queries, k=3).loc[("J", "A")]
        assert m["nDCG@3"] < 1

    def test_unannotated_query_is_excluded_not_zero(self, runs, queries):
        annotations = self.annotations(2, 2, 2).iloc[:2]  # le 3e résultat n'est pas encore annoté
        m = retrieval_metrics(runs, annotations, queries, k=3).loc[("J", "A")]
        assert m["jugés"] == "2/3"
        assert np.isnan(m["précision@3 stricte"]) and np.isnan(m["RR"])

    def test_no_relevant_event(self, runs, queries):
        m = retrieval_metrics(runs, self.annotations(0, 0, 0), queries, k=3).loc[("J", "A")]
        assert m["précision@3 stricte"] == 0 and m["RR"] == 0 and np.isnan(m["nDCG@3"])
        assert np.isnan(m["rappel@3 stricte"]) and np.isnan(m["rappel@3 large"])

    def test_recall_counts_relevant_events_of_the_whole_pool(self, runs, queries):
        """« d » est pertinent mais absent des résultats (trouvé par l'autre mode ou par les mots-clés)."""
        m = retrieval_metrics(runs, self.annotations(2, 1, 0, extra=2), queries, k=3).loc[("J", "A")]
        assert m["rappel@3 stricte"] == pytest.approx(1 / 2)   # a trouvé, d manqué
        assert m["rappel@3 large"] == pytest.approx(2 / 3)     # a et b trouvés, d manqué
        assert m["pertinents connus"] == 2

    def test_recall_at_smaller_k(self, runs, queries):
        m = retrieval_metrics(runs, self.annotations(0, 2, 2), queries, k=1).loc[("J", "A")]
        assert m["précision@1 stricte"] == 0 and m["rappel@1 stricte"] == 0
        m = retrieval_metrics(runs, self.annotations(0, 2, 2), queries, k=3).loc[("J", "A")]
        assert m["rappel@3 stricte"] == 1.0

    def test_metrics_by_k(self, runs, queries):
        table = metrics_by_k(runs, self.annotations(2, 0, 2), queries, ks=(1, 3))
        assert table.loc[(1, "A"), "précision stricte"] == 1.0
        assert table.loc[(1, "A"), "rappel strict"] == pytest.approx(1 / 2)
        assert table.loc[(3, "A"), "rappel strict"] == 1.0
        query_type = next(q.type for q in queries if q.id == "J")
        assert metrics_by_k(runs, self.annotations(2, 0, 2), queries, ks=(1,), exclude=(query_type,)).empty


class TestJudges:
    def test_agreement_perfect(self):
        a = agreement([1, 0, 1, 0], [1, 0, 1, 0])
        assert a["accord"] == 1.0 and a["kappa de Cohen"] == 1.0

    def test_agreement_counts_errors(self):
        a = agreement(human=[1, 0, 0, 1], judge=[1, 1, 0, 0])
        assert a["faux pertinents (juge trop indulgent)"] == 1
        assert a["faux non pertinents (juge trop sévère)"] == 1
        assert a["accord"] == 0.5

    def test_keyword_judge(self, events, queries):
        pool = pd.DataFrame({"query_id": ["J", "J"], "uid": ["1", "3"]})
        assert list(keyword_judge(pool, events, queries)) == [1, 0]


    @pytest.mark.parametrize("score, grade", [(0, 0), (0.25, 0), (0.5, 1), (0.75, 2), (1, 2), (float("nan"), None)])
    def test_ragas_grade(self, score, grade):
        assert ragas_grade(score) == grade

    def test_graded_agreement(self):
        perfect = graded_agreement([0, 1, 2, 2], [0, 1, 2, 2])
        assert perfect["même note"] == 1.0 and perfect["kappa pondéré (quadratique)"] == 1.0
        close = graded_agreement([0, 1, 2, 2], [0, 2, 2, 1])
        far = graded_agreement([0, 1, 2, 2], [2, 1, 0, 2])
        assert close["écart d'au plus 1 cran"] == 1.0 and far["écart d'au plus 1 cran"] == 0.5
        assert close["kappa pondéré (quadratique)"] > far["kappa pondéré (quadratique)"]


class TestRagasJudge:
    class FakeMetric:
        def __init__(self, scores):
            self.scores, self.calls = list(scores), 0

        async def single_turn_ascore(self, sample):
            self.calls += 1
            score = self.scores.pop(0)
            if isinstance(score, Exception):
                raise score
            return score

    @pytest.fixture
    def judge(self, tmp_path):
        from langchain_core.language_models import FakeListChatModel
        from ragas_judge import RagasJudge

        judge = RagasJudge(tmp_path / "verdicts.json", llm=FakeListChatModel(responses=["2"]))
        judge.metric = self.FakeMetric([0.75, float("nan"), ValueError("JSON invalide"), 0.0])
        return judge

    def test_scores_are_cached(self, judge, tmp_path):
        assert judge.judge("q", "ctx") == 0.75
        assert judge.judge("q", "ctx") == 0.75
        assert judge.metric.calls == 1
        assert list(json.loads((tmp_path / "verdicts.json").read_text()).values()) == [0.75]

    def test_failures_do_not_stop_and_are_retried(self, judge):
        judge.judge("q", "a")
        assert judge.judge("q", "b") is None   # NaN : pas de verdict
        assert judge.judge("q", "b") is None   # exception : pas de verdict, pas d'arrêt
        assert judge.judge("q", "b") == 0.0    # retenté au passage suivant
        assert judge.failures == 2

    def test_cache_key_depends_on_metric(self, tmp_path):
        from langchain_core.language_models import FakeListChatModel
        from ragas_judge import RagasJudge

        llm = FakeListChatModel(responses=["2"])
        relevance = RagasJudge(tmp_path / "a.json", metric="context_relevance", llm=llm)
        precision = RagasJudge(tmp_path / "b.json", metric="context_precision", llm=llm)
        assert relevance.key("q", "c", None) != precision.key("q", "c", None)

    def test_dated_question(self):
        from ragas_judge import dated_question

        assert dated_question("Que faire ce week-end ?", "2026-03-13") == (
            "(Nous sommes le vendredi 13 mars 2026.) Que faire ce week-end ?"
        )

    def test_real_context_relevance_metric_with_fake_llm(self, tmp_path):
        """La vraie métrique RAGAS, branchée sur un faux LLM qui répond toujours « 2 »."""
        from langchain_core.language_models import FakeListChatModel
        from ragas_judge import RagasJudge

        judge = RagasJudge(tmp_path / "v.json", llm=FakeListChatModel(responses=["2"]))
        assert judge.judge("Un concert de jazz", "Titre : Concert de jazz") == 1.0
        assert judge.judge("Une autre question", "Titre : Autre") == 1.0  # 2e appel : même boucle, pas d'erreur
