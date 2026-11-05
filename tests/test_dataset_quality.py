"""Le jeu de chunks est-il propre, structuré et prêt pour FAISS ?

Chaque test tourne sur l'échantillon local et, avec `pytest -m integration`,
sur un extrait réel de l'API.
"""

import re

import pandas as pd
from langchain_core.documents import Document

from chunking import METADATA_KEYS
from open_agenda import EXCLUDED_STATUSES, OCCITANIE_DEPARTMENTS, audit_events

# valeur manquante sérialisée en texte : "Conditions : nan", "Mode : None", ...
MISSING_VALUE = re.compile(r" : (nan|NaN|None|<NA>|NaT|\[\])\s*$", re.MULTILINE)
HTML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(\s[^>]*)?/?>|&[a-z]+;|&#\d+;")


def test_not_empty(dataset):
    events, chunks = dataset
    assert len(events) > 0
    assert len(chunks) >= len(events)


def test_every_event_has_chunks(dataset):
    events, chunks = dataset
    assert {c.metadata["uid"] for c in chunks} == set(events["uid"].astype(str))


def test_chunks_are_langchain_documents(dataset):
    _, chunks = dataset
    assert all(isinstance(c, Document) for c in chunks)


def test_ids_are_unique(dataset):
    events, chunks = dataset
    assert events["uid"].is_unique
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_no_excluded_status(dataset):
    events, _ = dataset
    assert not events["status"].isin(EXCLUDED_STATUSES).any()


def test_page_content_starts_with_title(dataset):
    _, chunks = dataset
    for c in chunks:
        assert c.page_content.startswith("Titre : "), c.metadata["chunk_id"]


def test_page_content_has_no_missing_value_artifacts(dataset):
    _, chunks = dataset
    for c in chunks:
        assert not MISSING_VALUE.search(c.page_content), (c.metadata["chunk_id"], c.page_content)


def test_page_content_has_no_html(dataset):
    _, chunks = dataset
    for c in chunks:
        match = HTML_TAG.search(c.page_content)
        assert match is None, (c.metadata["chunk_id"], match and match.group())


def test_metadata_schema(dataset):
    _, chunks = dataset
    for c in chunks:
        assert list(c.metadata) == METADATA_KEYS
        for key, value in c.metadata.items():
            assert value is None or isinstance(value, (str, int, float)), (c.metadata["chunk_id"], key, value)


def test_required_metadata_are_present(dataset):
    _, chunks = dataset
    for c in chunks:
        for key in ["uid", "title", "start", "end", "daterange", "department", "url"]:
            assert c.metadata[key], (c.metadata["chunk_id"], key)
        assert c.metadata["url"].startswith("https://")


def test_departments_are_normalized(dataset):
    _, chunks = dataset
    assert {c.metadata["department"] for c in chunks} <= set(OCCITANIE_DEPARTMENTS.values())


def test_dates_are_valid_and_ordered(dataset):
    _, chunks = dataset
    starts = pd.to_datetime([c.metadata["start"] for c in chunks], utc=True)
    ends = pd.to_datetime([c.metadata["end"] for c in chunks], utc=True)
    assert not starts.isna().any() and not ends.isna().any()
    assert (starts <= ends).all()


def test_audit_is_clean(dataset):
    events, _ = dataset
    report = audit_events(events)
    blocking = [
        "Titre manquant", "Statut annulé ou reporté", "Titre annonçant une annulation",
        "Département non normalisé", "Code postal hors Occitanie", "Dates illisibles ou début > fin",
        "HTML ou entités dans la description", "uid en double", "Doublon publié sur plusieurs agendas",
    ]
    assert report.loc[blocking, "nb"].sum() == 0, report.loc[blocking]
