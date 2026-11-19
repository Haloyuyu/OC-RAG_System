"""Tests de l'index FAISS : construction, exhaustivité, sauvegarde, recherche filtrée."""

import faiss
import numpy as np
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from search_eval import EvalQuery, evaluate_search, summarize
from vector_store import (
    HNSW_EF_SEARCH,
    benchmark_indexes,
    build_vector_store,
    distance_km,
    load_vector_store,
    make_faiss_index,
    metadata_filter,
    save_vector_store,
    search_events,
    verify_vector_store,
)

DIM = 64


@pytest.fixture
def embeddings():
    # embeddings factices : on teste la structure, pas la qualité sémantique
    return DeterministicFakeEmbedding(size=DIM)


@pytest.fixture
def store(dataset, embeddings):
    _, chunks = dataset
    return build_vector_store(chunks, embeddings, kind="hnsw")


class TestMakeIndex:
    def test_hnsw_parameters(self):
        index = make_faiss_index("hnsw", DIM)
        assert isinstance(index, faiss.IndexHNSWFlat)
        assert index.metric_type == faiss.METRIC_INNER_PRODUCT
        assert index.hnsw.efSearch == HNSW_EF_SEARCH

    def test_ivf_needs_training(self):
        assert not make_faiss_index("ivf", DIM, n_vectors=1000).is_trained

    def test_unknown_kind(self):
        with pytest.raises(ValueError):
            make_faiss_index("lsh", DIM)


@pytest.mark.parametrize("kind", ["flat", "hnsw", "ivf"])
def test_every_chunk_is_indexed(dataset, embeddings, kind):
    events, chunks = dataset
    store = build_vector_store(chunks, embeddings, kind=kind)
    report = verify_vector_store(store, chunks, events)
    assert report["ok"].all(), report[~report["ok"]]


def test_vectors_are_normalized(store):
    vectors = store.index.reconstruct_n(0, store.index.ntotal)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)


def test_metadata_are_stored_with_vectors(dataset, store):
    _, chunks = dataset
    for chunk in chunks:
        stored = store.docstore.search(chunk.metadata["chunk_id"])
        assert stored.page_content == chunk.page_content
        assert stored.metadata == chunk.metadata


class TestVerification:
    def test_detects_missing_chunk(self, dataset, embeddings):
        events, chunks = dataset
        store = build_vector_store(chunks[1:], embeddings)
        report = verify_vector_store(store, chunks, events)
        assert not report.loc["Chunks absents de l'index", "ok"]
        assert not report.loc["Vecteurs dans l'index = chunks", "ok"]

    def test_detects_missing_event(self, dataset, embeddings):
        events, chunks = dataset
        uid = chunks[0].metadata["uid"]
        store = build_vector_store([c for c in chunks if c.metadata["uid"] != uid], embeddings)
        report = verify_vector_store(store, chunks, events)
        assert report.loc["Événements absents de l'index", "obtenu"] == 1

    def test_detects_altered_metadata(self, dataset, store):
        events, chunks = dataset
        store.docstore.search(chunks[0].metadata["chunk_id"]).metadata["city"] = "Paris"
        report = verify_vector_store(store, chunks, events)
        assert report.loc["Texte ou métadonnées modifiés", "obtenu"] == 1


def test_save_and_reload(dataset, store, embeddings, tmp_path):
    events, chunks = dataset
    save_vector_store(store, tmp_path / "faiss")
    reloaded = load_vector_store(tmp_path / "faiss", embeddings)

    assert reloaded.index.hnsw.efSearch == HNSW_EF_SEARCH
    assert verify_vector_store(reloaded, chunks, events)["ok"].all()


class TestSearch:
    def test_finds_chunk_from_its_own_text(self, dataset, store):
        _, chunks = dataset
        target = chunks[0]
        doc, score = search_events(store, target.page_content, k=1)[0]
        assert doc.metadata["chunk_id"] == target.metadata["chunk_id"]
        assert score == pytest.approx(1, abs=1e-3)

    def test_one_result_per_event(self, store):
        results = search_events(store, "festival", k=10)
        uids = [doc.metadata["uid"] for doc, _ in results]
        assert len(uids) == len(set(uids))

    def test_filter_by_department(self, store):
        results = search_events(store, "festival", k=10, department="Gard")
        assert results and all(doc.metadata["department"] == "Gard" for doc, _ in results)

    def test_selective_filter_widens_search(self, dataset, embeddings):
        """Tous les événements du Gard sont trouvés même en partant d'un seul candidat.

        Index exact : HNSW, approché, peut rater un vecteur même quand on les demande tous.
        """
        _, chunks = dataset
        store = build_vector_store(chunks, embeddings, kind="flat")
        gard = {c.metadata["uid"] for c in chunks if c.metadata["department"] == "Gard"}
        results = search_events(store, "question sans rapport", k=len(gard), fetch_k=1, department="Gard")
        assert {doc.metadata["uid"] for doc, _ in results} == gard

    def test_filter_by_dates(self, store):
        results = search_events(store, "concert", k=10, start="2025-12-01", end="2025-12-31")
        assert results
        for doc, _ in results:
            assert doc.metadata["start"] <= "2025-12-31" and doc.metadata["end"] >= "2025-12-01"


class TestMetadataFilter:
    meta = {"department": "Gard", "city": "Nîmes", "start": "2025-12-05T19:00:00+00:00",
            "end": "2025-12-07T22:00:00+00:00", "latitude": 43.837, "longitude": 4.360}

    @pytest.mark.parametrize("filters, expected", [
        ({}, True),
        ({"department": "Gard"}, True),
        ({"department": "Lot"}, False),
        ({"city": "nîmes"}, True),
        ({"start": "2025-12-06", "end": "2025-12-06"}, True),   # pendant l'événement
        ({"start": "2025-12-08"}, False),                        # après la fin
        ({"end": "2025-12-04"}, False),                          # avant le début
        ({"department": ["Lot", "Gard"]}, True),
        ({"department": ["Lot", "Aude"]}, False),
        ({"near": (43.84, 4.36, 10)}, True),                     # à ~1 km
        ({"near": (43.61, 3.88, 20)}, False),                    # Montpellier, à ~45 km
    ])
    def test_filter(self, filters, expected):
        assert metadata_filter(**filters)(self.meta) is expected

    def test_near_excludes_events_without_coordinates(self):
        meta = {**self.meta, "latitude": None, "longitude": None}
        assert not metadata_filter(near=(43.84, 4.36, 10))(meta)


def test_distance_km():
    assert distance_km(43.6047, 1.4442, 43.6108, 3.8767) == pytest.approx(196, abs=2)  # Toulouse - Montpellier


def test_benchmark_exact_search_has_perfect_recall():
    rng = np.random.default_rng(0)
    vectors, queries = rng.random((2000, DIM)), rng.random((50, DIM))
    report = benchmark_indexes(vectors, queries, k=10)
    assert list(report.index) == ["flat", "hnsw", "ivf"]
    assert report.loc["flat", "rappel@10"] == 1.0
    assert (report["rappel@10"] > 0.5).all()


def test_evaluate_search(dataset, store):
    _, chunks = dataset
    queries = [EvalQuery("Concert de jazz", r"jazz"), EvalQuery("festival", r"festival", {"department": "Gard"})]
    results = evaluate_search(store, chunks, queries, k=2)
    assert list(results.index) == ["Concert de jazz", "festival"]
    assert results["filtres respectés"].all()
    assert summarize(results, k=2)["filtres toujours respectés"]
