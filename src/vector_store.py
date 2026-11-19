"""Index FAISS : construction, vérification, recherche et comparaison des algorithmes."""

import time

import faiss
import numpy as np
import pandas as pd
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

# HNSW : nombre de voisins par nœud et largeur d'exploration (construction / recherche)
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 128

# IVF : nombre de partitions explorées à la recherche
IVF_NPROBE = 16


def make_faiss_index(kind, dim, n_vectors=None):
    """Index FAISS en produit scalaire (= similarité cosinus sur vecteurs normalisés)."""
    if kind == "flat":
        return faiss.IndexFlatIP(dim)
    if kind == "hnsw":
        index = faiss.IndexHNSWFlat(dim, HNSW_M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
        index.hnsw.efSearch = HNSW_EF_SEARCH
        return index
    if kind == "ivf":
        # règle usuelle : ~4·√N partitions, avec au moins 39 vecteurs par partition pour l'entraînement
        n = n_vectors or 1
        nlist = max(1, min(int(4 * np.sqrt(n)), n // 39))
        index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.nprobe = IVF_NPROBE
        return index
    raise ValueError(f"Type d'index inconnu : {kind}")


def normalize(vectors):
    vectors = np.array(vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)
    return vectors


def build_vector_store(chunks, embeddings, kind="hnsw"):
    """Vectorise les chunks et les indexe avec leurs métadonnées."""
    texts = [c.page_content for c in chunks]
    vectors = normalize(embeddings.embed_documents(texts))

    index = make_faiss_index(kind, vectors.shape[1], len(vectors))
    if not index.is_trained:
        index.train(vectors)  # IVF : apprentissage des partitions (k-means)

    # vecteurs déjà normalisés : le produit scalaire est la similarité cosinus
    # (normalize_L2 de LangChain ne s'applique qu'à la distance euclidienne)
    store = FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=InMemoryDocstore(),
        index_to_docstore_id={},
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
    store.add_embeddings(
        text_embeddings=zip(texts, vectors.tolist()),
        metadatas=[c.metadata for c in chunks],
        ids=[c.metadata["chunk_id"] for c in chunks],
    )
    return store


def save_vector_store(store, path):
    store.save_local(str(path))


def load_vector_store(path, embeddings):
    """Recharge l'index et le docstore (aucun appel API pour les documents)."""
    # pickle produit par nous-mêmes : désérialisation autorisée
    return FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True)


# --- Vérification de l'index ---

def stored_vectors(store):
    """Tous les vecteurs de l'index, dans l'ordre des positions FAISS."""
    return store.index.reconstruct_n(0, store.index.ntotal)


def verify_vector_store(store, chunks, events, sample_size=500, seed=0):
    """Contrôles d'exhaustivité et d'intégrité. Renvoie un DataFrame (contrôle, attendu, obtenu, ok)."""
    ids = list(store.index_to_docstore_id.values())
    expected_ids = [c.metadata["chunk_id"] for c in chunks]
    docs = {i: store.docstore.search(i) for i in ids}
    stored_by_id = {c.metadata["chunk_id"]: c for c in chunks}

    indexed_uids = {d.metadata["uid"] for d in docs.values() if hasattr(d, "metadata")}
    expected_uids = set(events["uid"].astype(str))

    vectors = stored_vectors(store)
    norms = np.linalg.norm(vectors, axis=1)

    # chaque chunk retrouvé par son propre vecteur : prouve qu'il est cherchable
    rng = np.random.default_rng(seed)
    positions = rng.choice(len(ids), size=min(sample_size, len(ids)), replace=False)
    _, found = store.index.search(vectors[positions], 10)
    self_found = np.mean([pos in row for pos, row in zip(positions, found)])

    checks = [
        ("Vecteurs dans l'index = chunks", len(chunks), store.index.ntotal),
        ("Correspondances position -> id", len(chunks), len(store.index_to_docstore_id)),
        ("Ids de chunk uniques", len(chunks), len(set(ids))),
        ("Chunks absents de l'index", 0, len(set(expected_ids) - set(ids))),
        ("Ids inconnus dans l'index", 0, len(set(ids) - set(expected_ids))),
        ("Documents introuvables dans le docstore", 0, sum(not hasattr(d, "metadata") for d in docs.values())),
        ("Texte ou métadonnées modifiés", 0, sum(
            hasattr(d, "metadata") and i in stored_by_id
            and (d.page_content != stored_by_id[i].page_content or d.metadata != stored_by_id[i].metadata)
            for i, d in docs.items()
        )),
        ("Événements du jeu propre", len(expected_uids), len(expected_uids & indexed_uids)),
        ("Événements absents de l'index", 0, len(expected_uids - indexed_uids)),
        ("Vecteurs invalides (NaN ou norme ≠ 1)", 0, int((~np.isfinite(vectors).all(axis=1) | (np.abs(norms - 1) > 1e-3)).sum())),
        ("Chunks retrouvés par leur propre vecteur (top 10)", 1.0, round(float(self_found), 4)),
    ]
    report = pd.DataFrame(checks, columns=["contrôle", "attendu", "obtenu"])
    report["ok"] = [
        obtained >= expected if "retrouvés" in name else obtained == expected
        for name, expected, obtained in checks
    ]
    return report.set_index("contrôle")


# --- Recherche ---

def utc(value):
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

def distance_km(lat1, lon1, lat2, lon2):
    """Distance à vol d'oiseau (formule de haversine)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(6371 * 2 * np.arcsin(np.sqrt(a)))

def metadata_filter(start=None, end=None, department=None, city=None, near=None):
    """Filtre sur les métadonnées : événements qui chevauchent [start, end], lieu.

    `department` : un nom ou une liste de noms ; `near` : (lat, lon, rayon en km).
    """
    start = utc(start) if start is not None else None
    end = utc(end) if end is not None else None
    departments = {department} if isinstance(department, str) else set(department or [])

    def keep(meta):
        if departments and meta.get("department") not in departments:
            return False
        if city and str(meta.get("city") or "").lower() != city.lower():  # str() : NaN dans un DataFrame
            return False
        if near is not None:
            lat, lon, radius_km = near
            if meta.get("latitude") is None or distance_km(lat, lon, meta["latitude"], meta["longitude"]) > radius_km:
                return False
        if end is not None and pd.Timestamp(meta["start"]) > end:
            return False
        if start is not None and pd.Timestamp(meta["end"]) < start:
            return False
        return True

    return keep

def search_events(store, query, k=5, fetch_k=200, **filters):
    """Les k événements les plus proches, avec leur similarité cosinus (meilleur chunk par événement)."""
    filter_fn = metadata_filter(**filters) if filters else None
    query_vector = normalize([store.embedding_function.embed_query(query)])[0].tolist()

    while True:
        # avec un filtre, on garde tous les candidats qui le respectent parmi les fetch_k plus proches
        results = store.similarity_search_with_score_by_vector(
            query_vector, k=fetch_k if filter_fn else k * 4, fetch_k=fetch_k, filter=filter_fn
        )
        events, seen = [], set()
        for doc, score in results:
            if doc.metadata["uid"] not in seen:
                seen.add(doc.metadata["uid"])
                events.append((doc, score))
        # filtre très sélectif : on élargit la recherche plutôt que de renvoyer trop peu de résultats
        if len(events) >= k or filter_fn is None or fetch_k >= store.index.ntotal:
            return events[:k]
        fetch_k *= 4


# --- Comparaison des algorithmes ---

def memory_mb(index):
    return len(faiss.serialize_index(index)) / 1e6

def benchmark_indexes(vectors, queries, k=10, kinds=("flat", "hnsw", "ivf")):
    """Temps de construction, latence, mémoire et rappel@k par rapport à la recherche exacte."""
    vectors, queries = normalize(vectors), normalize(queries)
    rows, truth = [], None
    for kind in kinds:
        index = make_faiss_index(kind, vectors.shape[1], len(vectors))
        t0 = time.perf_counter()
        if not index.is_trained:
            index.train(vectors)
        index.add(vectors)
        build_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        _, found = zip(*(index.search(q[None, :], k) for q in queries))  # une requête à la fois, comme un chatbot
        latency_ms = 1000 * (time.perf_counter() - t0) / len(queries)
        found = np.vstack(found)

        if truth is None:
            truth = make_faiss_index("flat", vectors.shape[1])
            truth.add(vectors)
            _, truth = truth.search(queries, k)
        recall = np.mean([len(set(f) & set(t)) / k for f, t in zip(found, truth)])

        rows.append({
            "index": kind, "construction (s)": round(build_s, 2), "latence (ms/requête)": round(latency_ms, 3),
            "mémoire (Mo)": round(memory_mb(index), 1), f"rappel@{k}": round(float(recall), 4),
        })
    return pd.DataFrame(rows).set_index("index")
