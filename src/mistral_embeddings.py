"""Vectorisation des textes avec mistral-embed, avec cache sur disque."""

import hashlib
import os
import sqlite3

import numpy as np
from langchain_core.embeddings import Embeddings
from mistralai.client import Mistral
from mistralai.client.utils.retries import BackoffStrategy, RetryConfig

MODEL = "mistral-embed"
DIMENSION = 1024

# Limites d'une requête : on reste sous ~16k tokens (≈ 3 caractères / token en français)
MAX_BATCH_SIZE = 64
MAX_BATCH_CHARS = 48_000

# Réessaie automatiquement sur 429 (limite de débit) et 5XX
RETRY_CONFIG = RetryConfig(
    "backoff",
    BackoffStrategy(initial_interval=1_000, max_interval=60_000, exponent=2, max_elapsed_time=600_000),
    retry_connection_errors=True,
)


def batch_texts(texts, max_size=MAX_BATCH_SIZE, max_chars=MAX_BATCH_CHARS):
    """Découpe `texts` en lots respectant un nombre max de textes et de caractères."""
    batch, batch_chars = [], 0
    for text in texts:
        if batch and (len(batch) >= max_size or batch_chars + len(text) > max_chars):
            yield batch
            batch, batch_chars = [], 0
        batch.append(text)
        batch_chars += len(text)
    if batch:
        yield batch


def progress(iterable, show, total=None, desc="mistral-embed"):
    if not show:
        return iterable
    from tqdm.auto import tqdm
    return tqdm(iterable, total=total, desc=desc, unit="lot")


class MistralEmbeddings(Embeddings):
    """Adaptateur LangChain autour du client officiel `mistralai`."""

    def __init__(self, client=None, model=MODEL, show_progress=False):
        self.client = client or Mistral(api_key=os.environ["MISTRAL_API_KEY"], retry_config=RETRY_CONFIG)
        self.model = model
        self.show_progress = show_progress

    def _embed(self, texts):
        response = self.client.embeddings.create(model=self.model, inputs=texts)
        # l'API renvoie les vecteurs dans l'ordre des entrées, `index` le garantit
        return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]

    def embed_documents(self, texts):
        batches = list(batch_texts(texts))
        vectors = []
        for batch in progress(batches, self.show_progress):
            vectors.extend(self._embed(batch))
        return vectors

    def embed_query(self, text):
        return self._embed([text])[0]


class EmbeddingCache:
    """Vecteurs stockés dans SQLite, indexés par empreinte (modèle + texte).

    Chaque lot est enregistré dès qu'il est calculé : une interruption ne fait
    perdre que le lot en cours, et un texte inchangé n'est jamais revectorisé.
    """

    def __init__(self, path, model=MODEL):
        self.path = str(path)
        self.model = model
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB NOT NULL)")

    def key(self, text):
        return hashlib.sha256(f"{self.model}\n{text}".encode()).hexdigest()

    def get_many(self, texts):
        """{texte: vecteur} pour les textes déjà en cache."""
        keys = {self.key(t): t for t in texts}
        found = {}
        with sqlite3.connect(self.path) as db:
            key_list = list(keys)
            for i in range(0, len(key_list), 900):  # limite de paramètres SQLite
                part = key_list[i:i + 900]
                rows = db.execute(
                    f"SELECT key, vector FROM embeddings WHERE key IN ({','.join('?' * len(part))})", part
                )
                for key, blob in rows:
                    found[keys[key]] = np.frombuffer(blob, dtype=np.float32).tolist()
        return found

    def put_many(self, texts, vectors):
        with sqlite3.connect(self.path) as db:
            db.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?, ?)",
                [(self.key(t), np.asarray(v, dtype=np.float32).tobytes()) for t, v in zip(texts, vectors)],
            )

    def __len__(self):
        with sqlite3.connect(self.path) as db:
            return db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]


class CachedEmbeddings(Embeddings):
    """Ajoute un cache disque à n'importe quel modèle d'embeddings LangChain."""

    def __init__(self, embeddings, cache, show_progress=False):
        self.embeddings = embeddings
        self.cache = cache
        self.show_progress = show_progress

    def embed_documents(self, texts):
        cached = self.cache.get_many(texts)
        missing = list(dict.fromkeys(t for t in texts if t not in cached))  # sans doublons

        batches = list(batch_texts(missing))
        for batch in progress(batches, self.show_progress, desc=f"{self.cache.model} ({len(missing)} à calculer)"):
            vectors = self.embeddings.embed_documents(batch)
            self.cache.put_many(batch, vectors)
            cached.update(zip(batch, vectors))

        return [cached[t] for t in texts]

    def embed_query(self, text):
        return self.embeddings.embed_query(text)


def mistral_embeddings(cache_path=None, show_progress=False):
    """Modèle mistral-embed, avec cache disque si `cache_path` est fourni."""
    embeddings = MistralEmbeddings()
    if cache_path is None:
        return embeddings
    return CachedEmbeddings(embeddings, EmbeddingCache(cache_path), show_progress=show_progress)
