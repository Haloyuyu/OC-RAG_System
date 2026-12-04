"""Vectorisation locale (sentence-transformers) : gratuite, sans limite de débit, sans clé d'API.

Remplace mistral-embed, dont l'API est devenue payante. Le modèle e5 attend un préfixe qui distingue
la question (« query: ») du passage indexé (« passage: ») : sans lui, la recherche est nettement moins bonne.
"""

from langchain_core.embeddings import Embeddings

from mistral_embeddings import CachedEmbeddings, EmbeddingCache

# Mesuré sur 256 passages de l'index, processeur à 6 cœurs : e5-small 22 passages/s (384 dimensions),
# e5-base 8 passages/s (768 dimensions). e5-base est plus précis ; la vectorisation complète (~1 h 30)
# ne se fait qu'une fois, grâce au cache.
MODEL = "intfloat/multilingual-e5-base"
# Révision figée du modèle sur le Hub (commit) : la même version partout, pour des vecteurs reproductibles.
MODEL_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
BATCH_SIZE = 32


class LocalEmbeddings(Embeddings):
    def __init__(self, model_name=MODEL, model=None, batch_size=BATCH_SIZE, revision=MODEL_REVISION):
        """`model` : un objet qui a la méthode `encode` de SentenceTransformer (remplaçable dans les tests)."""
        if model is None:
            from sentence_transformers import SentenceTransformer  # import lent : seulement si nécessaire

            revision = revision if model_name == MODEL else None
            try:  # modèle déjà téléchargé : pas d'appel réseau (le Hub a déjà bloqué le démarrage de l'API)
                model = SentenceTransformer(model_name, device="cpu", revision=revision, local_files_only=True)
            except OSError:  # premier lancement : téléchargement (1,1 Go)
                model = SentenceTransformer(model_name, device="cpu", revision=revision)
        self.model_name = model_name
        self.model = model
        self.batch_size = batch_size

    def _encode(self, texts):
        # vecteurs normalisés : produit scalaire = similarité cosinus, comme avec mistral-embed
        vectors = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                    show_progress_bar=False)
        return [list(map(float, v)) for v in vectors]

    def embed_documents(self, texts):
        return self._encode([f"passage: {t}" for t in texts])

    def embed_query(self, text):
        return self._encode([f"query: {text}"])[0]


def local_embeddings(cache_path=None, model_name=MODEL, show_progress=False):
    """Modèle local, avec cache disque si `cache_path` est fourni (clé du cache : nom du modèle + texte)."""
    embeddings = LocalEmbeddings(model_name)
    if cache_path is None:
        return embeddings
    return CachedEmbeddings(embeddings, EmbeddingCache(cache_path, model=model_name), show_progress=show_progress)
