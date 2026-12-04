"""Tests de la vectorisation locale, avec un faux modèle (pas de téléchargement)."""

import re
from pathlib import Path

import numpy as np

from local_embeddings import MODEL, MODEL_REVISION, LocalEmbeddings, local_embeddings
from mistral_embeddings import CachedEmbeddings, EmbeddingCache


class FakeModel:
    """Imite SentenceTransformer.encode : enregistre les textes reçus, renvoie des vecteurs normalisés."""

    def __init__(self):
        self.seen = []

    def encode(self, texts, batch_size, normalize_embeddings, show_progress_bar):
        self.seen.extend(texts)
        vectors = np.array([[len(t), 1.0, 0.0] for t in texts])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True) if normalize_embeddings else vectors


def test_e5_prefixes():
    model = FakeModel()
    embeddings = LocalEmbeddings(model=model)
    embeddings.embed_documents(["Concert de jazz"])
    embeddings.embed_query("un concert ?")
    assert model.seen == ["passage: Concert de jazz", "query: un concert ?"]


def test_vectors_are_normalized_floats():
    vector = LocalEmbeddings(model=FakeModel()).embed_query("x")
    assert all(isinstance(x, float) for x in vector)
    assert np.linalg.norm(vector) == np.float64(1.0) or abs(np.linalg.norm(vector) - 1) < 1e-9


def test_cache_does_not_mix_models(tmp_path):
    path = tmp_path / "cache.sqlite"
    local = CachedEmbeddings(LocalEmbeddings(model=FakeModel()), EmbeddingCache(path, model="e5"))
    local.embed_documents(["Concert de jazz"])
    other = EmbeddingCache(path, model="mistral-embed")
    assert other.get_many(["Concert de jazz"]) == {}  # même texte, autre modèle : pas de vecteur réutilisé
    assert len(EmbeddingCache(path, model="e5").get_many(["Concert de jazz"])) == 1


def test_without_cache_path_returns_the_bare_model(monkeypatch):
    import local_embeddings as module

    monkeypatch.setattr(module, "LocalEmbeddings", lambda name: ("modèle", name))
    assert local_embeddings() == ("modèle", module.MODEL)


def test_rebuilt_index_keeps_documents_and_metadata(dataset):
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from build_local_index import check_same_documents, indexed_documents
    from vector_store import build_vector_store

    _, chunks = dataset
    old = build_vector_store(chunks, DeterministicFakeEmbedding(size=16), kind="flat")
    new = build_vector_store(indexed_documents(old), LocalEmbeddings(model=FakeModel()), kind="flat")
    assert check_same_documents(old, new) == len(chunks)
    assert new.index.d == 3  # dimension du nouveau modèle


def test_docker_image_downloads_the_pinned_model():
    """Le Dockerfile télécharge la même révision du modèle que celle figée dans le code."""
    dockerfile = (Path(__file__).parent.parent / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"ARG EMBEDDING_MODEL=(\S+)", dockerfile).group(1) == MODEL
    assert re.search(r"ARG EMBEDDING_REVISION=(\S+)", dockerfile).group(1) == MODEL_REVISION
