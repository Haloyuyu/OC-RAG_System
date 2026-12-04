"""Reconstruction de l'index : chaîne complète sur l'échantillon, sans réseau (collecte et embeddings factices)."""

from datetime import date, timedelta

import pandas as pd
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from index_builder import MANIFEST, build_index, default_window, load_index, read_manifest
from open_agenda import COLUMNS


class FakeFetch:
    """Remplace fetch_events : renvoie l'échantillon brut et garde les paramètres reçus."""

    def __init__(self, raw):
        self.raw, self.calls = raw, []

    def __call__(self, start, end, limit=None):
        self.calls.append((start, end, limit))
        return self.raw


@pytest.fixture
def embeddings():
    return DeterministicFakeEmbedding(size=32)


def test_build_index_runs_the_whole_pipeline(tmp_path, raw_sample, expected_uids, embeddings):
    fetch, steps = FakeFetch(raw_sample), []
    target = tmp_path / "live"
    store, manifest = build_index(target, embeddings, start=date(2026, 12, 1), end=date(2027, 12, 1), limit=50,
                                  fetch=fetch, progress=steps.append)
    assert fetch.calls == [("2026-12-01", "2027-12-01", 50)]
    assert steps == ["collecte", "nettoyage", "découpage", "vectorisation", "vérification", "enregistrement"]
    assert manifest["raw_events"] == len(raw_sample) and manifest["events"] == len(expected_uids)
    assert manifest["passages"] == store.index.ntotal and manifest["removed"]["Statut annulé ou reporté"] == 2
    assert manifest["window"] == {"start": "2026-12-01", "end": "2027-12-01"}

    reloaded, saved = load_index(target, embeddings)
    assert saved == manifest and reloaded.index.ntotal == store.index.ntotal
    assert {d.metadata["uid"] for d in reloaded.docstore._dict.values()} == set(expected_uids)


def test_rebuilding_keeps_the_previous_index(tmp_path, raw_sample, embeddings):
    target = tmp_path / "live"
    build_index(target, embeddings, start=date(2026, 1, 1), fetch=FakeFetch(raw_sample))
    first = read_manifest(target)
    build_index(target, embeddings, start=date(2026, 2, 1), fetch=FakeFetch(raw_sample.head(1)))
    assert read_manifest(target)["events"] == 1
    assert read_manifest(tmp_path / "live.previous") == first
    assert not (tmp_path / "live.tmp").exists()


def test_failed_build_leaves_the_current_index_untouched(tmp_path, raw_sample, embeddings):
    target = tmp_path / "live"
    build_index(target, embeddings, start=date(2026, 1, 1), fetch=FakeFetch(raw_sample))
    before = (target / MANIFEST).read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Aucun événement"):
        build_index(target, embeddings, start=date(2026, 1, 1), fetch=FakeFetch(pd.DataFrame(columns=COLUMNS)))
    assert (target / MANIFEST).read_text(encoding="utf-8") == before


def test_default_window():
    assert default_window(today=date(2026, 12, 4)) == (date(2026, 12, 4), date(2026, 12, 4) + timedelta(days=365))
    assert default_window(date(2026, 1, 1), date(2026, 1, 31)) == (date(2026, 1, 1), date(2026, 1, 31))
    with pytest.raises(ValueError):
        default_window(date(2026, 2, 1), date(2026, 1, 1))
