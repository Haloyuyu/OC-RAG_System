"""Tests de la vectorisation Mistral et du cache disque."""

from types import SimpleNamespace

import numpy as np
import pytest

from mistral_embeddings import (
    DIMENSION,
    CachedEmbeddings,
    EmbeddingCache,
    MistralEmbeddings,
    batch_texts,
)


class FakeEmbeddingsAPI:
    """Imite `client.embeddings` : vecteur déterministe par texte, ordre des réponses mélangé."""

    def __init__(self, fail_after=None):
        self.calls = []
        self.fail_after = fail_after

    def create(self, model, inputs):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise ConnectionError("coupure réseau simulée")
        self.calls.append(inputs)
        data = [SimpleNamespace(index=i, embedding=self.vector(text)) for i, text in enumerate(inputs)]
        return SimpleNamespace(data=list(reversed(data)))

    @staticmethod
    def vector(text):
        rng = np.random.default_rng(abs(hash(text)) % 2**32)
        return rng.random(DIMENSION).astype(np.float32).tolist()


def fake_mistral(api):
    return MistralEmbeddings(client=SimpleNamespace(embeddings=api))


@pytest.fixture
def fake_api():
    return FakeEmbeddingsAPI()


@pytest.fixture
def embeddings(fake_api):
    return fake_mistral(fake_api)


class TestBatchTexts:
    def test_respects_max_size(self):
        batches = list(batch_texts(["a"] * 10, max_size=4))
        assert [len(b) for b in batches] == [4, 4, 2]

    def test_respects_max_chars(self):
        batches = list(batch_texts(["x" * 40] * 5, max_chars=100))
        assert [len(b) for b in batches] == [2, 2, 1]

    def test_text_longer_than_limit_gets_its_own_batch(self):
        batches = list(batch_texts(["court", "x" * 500, "court"], max_chars=100))
        assert batches == [["court"], ["x" * 500], ["court"]]

    def test_keeps_order_and_all_texts(self):
        texts = [f"texte {i}" for i in range(200)]
        assert [t for b in batch_texts(texts) for t in b] == texts

    def test_empty_input(self):
        assert list(batch_texts([])) == []


class TestMistralEmbeddings:
    def test_one_vector_per_text_in_input_order(self, embeddings):
        texts = ["concert", "atelier", "exposition"]
        assert embeddings.embed_documents(texts) == [FakeEmbeddingsAPI.vector(t) for t in texts]

    def test_vectors_have_model_dimension(self, embeddings):
        assert all(len(v) == DIMENSION for v in embeddings.embed_documents(["a", "b"]))
        assert len(embeddings.embed_query("a")) == DIMENSION

    def test_documents_are_sent_in_batches(self, embeddings, fake_api):
        embeddings.embed_documents([f"texte {i}" for i in range(150)])
        assert [len(call) for call in fake_api.calls] == [64, 64, 22]


class TestCache:
    @pytest.fixture
    def cache(self, tmp_path):
        return EmbeddingCache(tmp_path / "cache.sqlite")

    def test_roundtrip(self, cache):
        cache.put_many(["a", "b"], [[1.0, 2.0], [3.0, 4.0]])
        assert cache.get_many(["a", "b", "c"]) == {"a": [1.0, 2.0], "b": [3.0, 4.0]}
        assert len(cache) == 2

    def test_key_depends_on_model(self, tmp_path):
        assert EmbeddingCache(tmp_path / "x.sqlite", model="m1").key("a") != EmbeddingCache(
            tmp_path / "y.sqlite", model="m2").key("a")

    def test_many_keys(self, cache):
        texts = [f"t{i}" for i in range(2000)]  # au-delà de la limite de paramètres SQLite
        cache.put_many(texts, [[float(i)] for i in range(2000)])
        assert len(cache.get_many(texts)) == 2000

    def test_cached_texts_are_not_recomputed(self, cache, fake_api, embeddings):
        cached = CachedEmbeddings(embeddings, cache)
        first = cached.embed_documents(["a", "b", "c"])
        calls = len(fake_api.calls)

        second = cached.embed_documents(["c", "a", "b"])

        assert len(fake_api.calls) == calls
        assert second == [first[2], first[0], first[1]]

    def test_only_missing_texts_are_computed(self, cache, fake_api, embeddings):
        cached = CachedEmbeddings(embeddings, cache)
        cached.embed_documents(["a", "b"])
        fake_api.calls.clear()

        cached.embed_documents(["a", "b", "c", "c"])

        assert fake_api.calls == [["c"]]

    def test_resume_after_interruption(self, cache):
        """Une coupure en cours de route ne fait perdre que le lot en cours."""
        texts = [f"texte {i}" for i in range(200)]
        crashing = CachedEmbeddings(fake_mistral(FakeEmbeddingsAPI(fail_after=2)), cache)
        with pytest.raises(ConnectionError):
            crashing.embed_documents(texts)
        assert len(cache) == 128  # 2 lots de 64 sauvegardés

        api = FakeEmbeddingsAPI()
        vectors = CachedEmbeddings(fake_mistral(api), cache).embed_documents(texts)

        assert sum(len(c) for c in api.calls) == 72  # seulement le reste
        assert np.allclose(vectors, [FakeEmbeddingsAPI.vector(t) for t in texts])

    def test_vectors_are_stored_as_float32(self, cache):
        cache.put_many(["a"], [[0.1, 0.2]])
        assert cache.get_many(["a"])["a"] == pytest.approx([0.1, 0.2])


@pytest.mark.integration
def test_real_mistral_api():
    embeddings = MistralEmbeddings()
    vectors = embeddings.embed_documents(["Concert de jazz à Toulouse", "Atelier poterie pour enfants"])
    query = embeddings.embed_query("Où écouter de la musique à Toulouse ?")

    assert len(vectors) == 2
    assert all(len(v) == DIMENSION for v in vectors + [query])

    # la question sur la musique doit être plus proche du concert que de l'atelier
    similarity = [np.dot(query, v) / (np.linalg.norm(query) * np.linalg.norm(v)) for v in vectors]
    assert similarity[0] > similarity[1]
