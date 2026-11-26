"""Reconstruit l'index FAISS avec les embeddings locaux (e5), à partir des passages de l'index mistral-embed.

Les passages et leurs métadonnées sont repris tels quels : seuls les vecteurs changent. Aucun appel d'API.
Usage, depuis la racine du projet : python src/build_local_index.py
La vectorisation est mise en cache passage par passage : une interruption ne fait perdre que le lot en cours.
"""

import argparse
import sys
import time

from langchain_core.embeddings import DeterministicFakeEmbedding

from local_embeddings import MODEL, local_embeddings
from vector_store import build_vector_store, load_vector_store, save_vector_store


def indexed_documents(store):
    """Les passages d'un index, dans l'ordre de leurs vecteurs."""
    return [store.docstore.search(store.index_to_docstore_id[i]) for i in range(store.index.ntotal)]


def check_same_documents(old, new):
    """Mêmes passages, mêmes identifiants, mêmes métadonnées : seul le modèle d'embeddings a changé."""
    old_docs = {d.metadata["chunk_id"]: d for d in indexed_documents(old)}
    new_docs = {d.metadata["chunk_id"]: d for d in indexed_documents(new)}
    assert old_docs.keys() == new_docs.keys(), "passages différents"
    for chunk_id, doc in old_docs.items():
        assert new_docs[chunk_id].page_content == doc.page_content, chunk_id
        assert new_docs[chunk_id].metadata == doc.metadata, chunk_id
    return len(new_docs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="data/faiss_index", help="index mistral-embed (passages à reprendre)")
    parser.add_argument("--target", default="data/faiss_index_e5")
    parser.add_argument("--cache", default="data/embeddings_e5.sqlite")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # les vecteurs mistral-embed ne servent pas : un faux modèle suffit pour relire les passages
    source = load_vector_store(args.source, DeterministicFakeEmbedding(size=1024))
    documents = indexed_documents(source)
    print(f"{len(documents)} passages à vectoriser avec {MODEL}", flush=True)

    start = time.perf_counter()
    target = build_vector_store(documents, local_embeddings(args.cache, show_progress=True), kind="hnsw")
    print(f"vectorisation et indexation : {(time.perf_counter() - start) / 60:.0f} min", flush=True)

    print(f"vérification : {check_same_documents(source, target)} passages identiques à l'index d'origine", flush=True)
    save_vector_store(target, args.target)
    print(f"index enregistré dans {args.target}", flush=True)


if __name__ == "__main__":
    main()
