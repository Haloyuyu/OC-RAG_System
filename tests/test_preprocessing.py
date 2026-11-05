"""Tests unitaires du décodage, de la normalisation, du nettoyage et de l'audit."""

import json

import numpy as np
import pandas as pd
import pytest

from open_agenda import (
    CANCELLED_TITLE,
    CLEANING_RULES,
    audit_events,
    clean_events,
    clean_text,
    coordinates,
    decode_columns,
    fold,
    is_empty,
    label_fr,
    normalize_department,
    normalize_events,
    normalize_postalcode,
    prepare_events,
    registration_links,
)

from conftest import raw_event


class TestIsEmpty:
    @pytest.mark.parametrize("value", [None, np.nan, pd.NA, "", [], {}])
    def test_empty_values(self, value):
        assert is_empty(value)

    @pytest.mark.parametrize("value", ["texte", 0, 0.0, ["a"], {"a": 1}, False])
    def test_non_empty_values(self, value):
        assert not is_empty(value)


class TestLabelFr:
    def test_label_dict(self):
        assert label_fr('{"id": 1, "label": {"fr": "Sur place", "en": "In situ"}}') == "Sur place"

    def test_label_plain_string(self):
        assert label_fr('{"id": 2, "label": "En ligne"}') == "En ligne"

    def test_label_without_french(self):
        assert label_fr('{"id": 1, "label": {"en": "Scheduled"}}') is None

    @pytest.mark.parametrize("value", [None, np.nan, ""])
    def test_missing_value(self, value):
        assert label_fr(value) is None


class TestRegistrationLinks:
    def test_extracts_values(self):
        value = json.dumps([{"type": "link", "value": "https://a.fr"}, {"type": "phone", "value": "0102030405"}])
        assert registration_links(value) == ["https://a.fr", "0102030405"]

    def test_skips_null_values(self):
        value = json.dumps([{"type": "link", "value": "https://a.fr"}, {"type": "phone", "value": None}])
        assert registration_links(value) == ["https://a.fr"]

    @pytest.mark.parametrize("value", [None, np.nan, ""])
    def test_missing_value(self, value):
        assert registration_links(value) == []


class TestCleanText:
    def test_removes_tags(self):
        assert clean_text("<p>Venez <b>nombreux</b> !</p>") == "Venez nombreux !"

    def test_decodes_html_entities(self):
        assert clean_text("Arts &amp; métiers&nbsp;: 3 &gt; 2") == "Arts & métiers : 3 > 2"

    def test_removes_markdown(self):
        assert clean_text("# **Atelier** [inscription](https://a.fr)") == "Atelier inscription"

    def test_normalizes_whitespace(self):
        assert clean_text("ligne 1\n\n   ligne\t2") == "ligne 1 ligne 2"

    @pytest.mark.parametrize("value", [None, np.nan, ""])
    def test_missing_value(self, value):
        assert clean_text(value) == ""


class TestLocation:
    @pytest.mark.parametrize("value, expected", [
        ("31000", "31000"), ("9230", "09230"), ("LARREULE 65700", "65700"), (None, None), ("abc", None),
    ])
    def test_normalize_postalcode(self, value, expected):
        assert normalize_postalcode(value) == expected

    @pytest.mark.parametrize("department", ["HAUTE GARONNE", "Haute Garonne", "haute-garonne"])
    def test_department_spelling_variants(self, department):
        assert normalize_department(None, department) == "Haute-Garonne"

    @pytest.mark.parametrize("department, expected", [
        ("Erau", "Hérault"), ("Haute-Pyrénées", "Hautes-Pyrénées"), ("tarn & garonne", "Tarn-et-Garonne"),
    ])
    def test_department_aliases(self, department, expected):
        assert normalize_department(None, department) == expected

    def test_postalcode_wins_over_department_name(self):
        assert normalize_department("48400", "Le lamentin") == "Lozère"

    def test_postalcode_outside_occitanie(self):
        assert normalize_department("72400", "Pyrénées-Orientales") is None

    def test_coordinates_inside_occitanie(self):
        assert coordinates({"lat": 43.6, "lon": 1.44}) == (43.6, 1.44)

    @pytest.mark.parametrize("value", [{"lat": 48.7, "lon": 2.2}, None, {"lat": None, "lon": 1.0}])
    def test_invalid_coordinates(self, value):
        assert coordinates(value) == (None, None)


def test_fold():
    assert fold("Tarn-et-Garonne") == fold("TARN & GARONNE") == "tarn garonne"


@pytest.mark.parametrize("title", [
    "ANNULE - Visites guidées du port", "Concert d'orgue - Annulé", "[ANNULÉ] Polifònic System",
    "Ateliers Numériques : annulé, ne pas positionner", "Le concert sera reprogrammé à une date ultérieure",
])
def test_cancelled_titles(title):
    assert CANCELLED_TITLE.search(title)


@pytest.mark.parametrize("title", [
    "Fête de quartier (en extérieur, annulé en cas de pluie)", "[Reporté au vendredi 13 février] Portes ouvertes",
])
def test_titles_that_are_not_cancellations(title):
    assert not CANCELLED_TITLE.search(title)


class TestNormalizeEvents:
    def normalized(self, **overrides):
        return normalize_events(decode_columns(pd.DataFrame([raw_event(**overrides)]))).iloc[0]

    def test_texts_are_cleaned(self):
        assert self.normalized()["longdescription_fr"] == "Venez nombreux & en famille !"

    def test_age_sentinels_become_missing(self):
        row = self.normalized(age_min=0, age_max=121)
        assert pd.isna(row["age_min"]) and pd.isna(row["age_max"])

    def test_dates_are_parsed_in_utc(self):
        assert self.normalized()["firstdate_begin"] == pd.Timestamp("2026-03-14T19:00:00Z")

    def test_does_not_mutate_input(self, raw_sample):
        decoded = decode_columns(raw_sample)
        original = decoded.copy()
        normalize_events(decoded)
        pd.testing.assert_frame_equal(decoded, original)


def test_decode_columns_does_not_mutate_input(raw_sample):
    original = raw_sample.copy()
    decode_columns(raw_sample)
    pd.testing.assert_frame_equal(raw_sample, original)


class TestCleanEvents:
    def test_keeps_only_valid_events(self, raw_sample, expected_uids):
        events, _ = prepare_events(raw_sample)
        assert sorted(events["uid"]) == expected_uids

    def test_report_counts_every_rule(self, raw_sample):
        _, report = prepare_events(raw_sample)
        assert list(report.index) == list(CLEANING_RULES)
        assert report.to_dict() == {
            "Statut annulé ou reporté": 2,
            "Sans titre en français": 1,
            "Titre annonçant une annulation": 1,
            "Code postal hors Occitanie": 1,
            "Dates invalides": 1,
            "uid en double": 1,
            "Doublon publié sur plusieurs agendas": 1,
        }

    def test_report_adds_up(self, raw_sample):
        events, report = prepare_events(raw_sample)
        assert len(events) + report.sum() == len(raw_sample)

    def test_duplicate_keeps_most_recent(self):
        df = normalize_events(decode_columns(pd.DataFrame([
            raw_event(uid="old", updatedat="2025-01-01T00:00:00+00:00"),
            raw_event(uid="new", updatedat="2026-01-01T00:00:00+00:00"),
        ])))
        events, _ = clean_events(df)
        assert list(events["uid"]) == ["new"]

    def test_same_title_different_place_is_not_a_duplicate(self):
        df = normalize_events(decode_columns(pd.DataFrame([
            raw_event(uid="a"), raw_event(uid="b", location_name="Médiathèque"),
        ])))
        events, _ = clean_events(df)
        assert len(events) == 2


class TestAudit:
    def test_detects_anomalies_before_cleaning(self, raw_sample):
        report = audit_events(decode_columns(raw_sample))
        assert report.loc["Statut annulé ou reporté", "nb"] == 2
        assert report.loc["Département non normalisé", "nb"] == 1
        assert report.loc["Code postal hors Occitanie", "nb"] == 1
        assert report.loc["Coordonnées hors Occitanie", "nb"] == 1
        assert report.loc["uid en double", "nb"] == 1

    def test_no_blocking_anomaly_after_cleaning(self, raw_sample):
        events, _ = prepare_events(raw_sample)
        report = audit_events(events)
        blocking = [
            "Titre manquant", "Statut annulé ou reporté", "Titre annonçant une annulation",
            "Département non normalisé", "Code postal hors Occitanie", "Dates illisibles ou début > fin",
            "HTML ou entités dans la description", "uid en double", "Doublon publié sur plusieurs agendas",
        ]
        assert report.loc[blocking, "nb"].sum() == 0
