"""Reconstruction de l'index servi par l'API : collecte OpenAgenda, nettoyage, découpage, vectorisation, index.

C'est la chaîne du notebook `open-agenda.ipynb`, en une fonction. L'index n'est enregistré que si toutes les
vérifications passent, et il remplace l'ancien d'un coup (l'ancien est gardé à côté, en `.previous`) : une
reconstruction qui échoue en cours de route ne laisse jamais d'index à moitié écrit.
"""

import json
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from chunking import build_chunks
from open_agenda import fetch_events, prepare_events
from vector_store import build_vector_store, load_vector_store, save_vector_store, verify_vector_store

MANIFEST = "manifest.json"
DEFAULT_WINDOW_DAYS = 365  # sans date de fin : un an d'événements à partir de la date de début


class IndexCheckError(RuntimeError):
    """Une vérification de l'index a échoué : il n'est pas enregistré."""


def default_window(start=None, end=None, today=None):
    """Fenêtre de collecte : par défaut, d'aujourd'hui à un an."""
    start = start or today or date.today()
    end = end or start + timedelta(days=DEFAULT_WINDOW_DAYS)
    if end < start:
        raise ValueError("La date de fin précède la date de début.")
    return start, end


def build_index(target, embeddings, start=None, end=None, limit=None, fetch=fetch_events,
                progress=lambda step: None):
    """Construit l'index des événements qui chevauchent [start, end] et l'enregistre dans `target`.

    `fetch` télécharge les événements bruts (remplaçable dans les tests) ; `progress(étape)` est appelé au début
    de chaque étape. Renvoie (vector store, manifeste).
    """
    start, end = default_window(start, end)
    progress("collecte")
    raw = fetch(start=start.isoformat(), end=end.isoformat(), limit=limit)
    progress("nettoyage")
    events, removed = prepare_events(raw)
    if events.empty:
        raise ValueError(f"Aucun événement à indexer entre le {start} et le {end}.")
    progress("découpage")
    chunks = build_chunks(events)
    progress("vectorisation")
    store = build_vector_store(chunks, embeddings, kind="hnsw")
    progress("vérification")
    report = verify_vector_store(store, chunks, events)
    failed = report[~report["ok"]]
    if not failed.empty:
        raise IndexCheckError("Vérifications échouées : " + " ; ".join(
            f"{name} (attendu {row.attendu}, obtenu {row.obtenu})" for name, row in failed.iterrows()))
    progress("enregistrement")
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "limit": limit,
        "raw_events": len(raw),
        "events": len(events),
        "removed": {rule: int(n) for rule, n in removed.items()},
        "passages": len(chunks),
        "embedding_model": getattr(getattr(embeddings, "cache", None), "model", None),
    }
    save_index(store, manifest, Path(target))
    return store, manifest


def save_index(store, manifest, target):
    """Écrit l'index à côté de `target`, puis échange les dossiers : l'ancien index devient `<target>.previous`."""
    target = Path(target)
    staging = target.with_name(target.name + ".tmp")
    previous = target.with_name(target.name + ".previous")
    shutil.rmtree(staging, ignore_errors=True)
    save_vector_store(store, staging)
    (staging / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    if target.exists():
        shutil.rmtree(previous, ignore_errors=True)
        target.rename(previous)
    staging.rename(target)


def read_manifest(path):
    """Manifeste d'un index construit par `build_index`, ou None (index construit autrement)."""
    manifest = Path(path) / MANIFEST
    return json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None


def load_index(path, embeddings):
    """(vector store, manifeste ou None)."""
    return load_vector_store(str(path), embeddings), read_manifest(path)
