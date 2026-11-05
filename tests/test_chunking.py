"""Tests du découpage en chunks et des métadonnées."""

import pandas as pd
import pytest

from chunking import (
    CHUNK_SIZE,
    METADATA_KEYS,
    age_text,
    build_chunks,
    event_body,
    event_header,
    make_splitter,
)
from open_agenda import prepare_events


@pytest.fixture
def events(raw_sample):
    events, _ = prepare_events(raw_sample)
    return events.set_index("uid", drop=False)


@pytest.fixture
def chunks(events):
    return build_chunks(events)


def by_uid(chunks, uid):
    return [c for c in chunks if c.metadata["uid"] == uid]


@pytest.mark.parametrize("age_min, age_max, expected", [
    (6, 12, "de 6 à 12 ans"), (6, None, "à partir de 6 ans"), (None, 12, "jusqu'à 12 ans"), (None, None, None),
])
def test_age_text(age_min, age_max, expected):
    assert age_text(age_min, age_max) == expected


class TestContent:
    def test_header_has_identity(self, events):
        header = event_header(events.loc["1"])
        assert header == (
            "Titre : Concert de jazz\nDates : Samedi 14 mars, 20h00\n"
            "Lieu : Jardin des Plantes, 31 allée Jules Guesde, Toulouse, Haute-Garonne"
        )

    def test_body_has_practical_info(self, events):
        body = event_body(events.loc["1"])
        assert "Description : Venez nombreux & en famille !" in body
        assert "Conditions : Gratuit" in body
        assert "Âge : à partir de 6 ans" in body
        assert "Inscription : sur inscription" in body

    def test_body_has_no_url(self, chunks):
        assert not any("http" in c.page_content for c in chunks)

    def test_summary_identical_to_title_is_skipped(self, events):
        assert "Résumé" not in event_body(events.loc["3"])


class TestSplitting:
    def test_short_event_is_one_chunk(self, chunks):
        assert len(by_uid(chunks, "1")) == 1

    def test_long_event_is_split(self, chunks):
        parts = by_uid(chunks, "7")
        assert len(parts) > 1
        assert [p.metadata["chunk_index"] for p in parts] == list(range(len(parts)))
        assert all(p.metadata["chunk_count"] == len(parts) for p in parts)

    def test_every_chunk_starts_with_header(self, events, chunks):
        for chunk in chunks:
            assert chunk.page_content.startswith(event_header(events.loc[chunk.metadata["uid"]]))

    def test_body_part_respects_chunk_size(self, events, chunks):
        for chunk in chunks:
            header = event_header(events.loc[chunk.metadata["uid"]])
            assert len(chunk.page_content) - len(header) - 1 <= CHUNK_SIZE

    def test_no_text_is_lost(self, events, chunks):
        """Chaque phrase de la description se retrouve dans au moins un chunk."""
        parts = " ".join(c.page_content for c in by_uid(chunks, "7"))
        for i in range(60):
            assert f"Phrase numéro {i} " in parts

    def test_consecutive_chunks_overlap(self):
        splitter = make_splitter(chunk_size=100, chunk_overlap=30)
        parts = splitter.split_text(" ".join(f"mot{i}" for i in range(100)))
        for a, b in zip(parts, parts[1:]):
            assert a.split()[-1] in b.split()

    def test_chunk_ids_are_unique_and_stable(self, events):
        first, second = build_chunks(events), build_chunks(events)
        ids = [c.metadata["chunk_id"] for c in first]
        assert len(ids) == len(set(ids))
        assert ids == [c.metadata["chunk_id"] for c in second]


class TestMetadata:
    def test_schema(self, chunks):
        for chunk in chunks:
            assert list(chunk.metadata) == METADATA_KEYS

    def test_simple_types_only(self, chunks):
        for chunk in chunks:
            for key, value in chunk.metadata.items():
                assert value is None or isinstance(value, (str, int, float)), (key, value)

    def test_values(self, chunks):
        meta = by_uid(chunks, "1")[0].metadata
        assert meta["chunk_id"] == "1-0"
        assert meta["start"] == "2026-03-14T19:00:00+00:00"
        assert meta["city"] == "Toulouse"
        assert meta["department"] == "Haute-Garonne"
        assert (meta["latitude"], meta["longitude"]) == (43.59, 1.45)
        assert meta["description"] == "Un concert en plein air"
        assert meta["keywords"] == "jazz, concert"
        assert meta["age_min"] == 6 and meta["age_max"] is None
        assert meta["registration"] == "https://billetterie.fr"
        assert meta["url"] == "https://openagenda.com/e/1"

    def test_invalid_coordinates_are_empty(self, chunks):
        meta = by_uid(chunks, "2")[0].metadata
        assert meta["latitude"] is None and meta["longitude"] is None
        assert meta["department"] == "Haute-Garonne"

    def test_dates_are_iso_and_ordered(self, chunks):
        for chunk in chunks:
            assert pd.Timestamp(chunk.metadata["start"]) <= pd.Timestamp(chunk.metadata["end"])
