import json

import numpy as np
import pandas as pd
import pytest
from dotenv import load_dotenv

from chunking import build_chunks
from open_agenda import COLUMNS, fetch_events, prepare_events

load_dotenv()  # MISTRAL_API_KEY pour les tests d'intégration

LONG_TEXT = " ".join(f"Phrase numéro {i} de la description détaillée du festival." for i in range(60))


def label(fr):
    return json.dumps({"id": 1, "label": {"fr": fr, "en": "..."}})


def raw_event(**overrides):
    """Un enregistrement brut tel que renvoyé par /exports/json."""
    event = {
        "uid": "1",
        "title_fr": "Concert de jazz",
        "description_fr": "Un concert en plein air",
        "longdescription_fr": "<p>Venez <b>nombreux</b> &amp; en famille !</p>",
        "keywords_fr": ["jazz", "concert"],
        "conditions_fr": "Gratuit",
        "originagenda_title": "Ville de Toulouse",
        "canonicalurl": "https://openagenda.com/e/1",
        "daterange_fr": "Samedi 14 mars, 20h00",
        "firstdate_begin": "2026-03-14T19:00:00+00:00",
        "lastdate_end": "2026-03-14T22:00:00+00:00",
        "updatedat": "2026-02-01T10:00:00+00:00",
        "location_name": "Jardin des Plantes",
        "location_address": "31 allée Jules Guesde",
        "location_postalcode": "31000",
        "location_city": "Toulouse",
        "location_department": "Haute-Garonne",
        "location_coordinates": {"lon": 1.45, "lat": 43.59},
        "location_website": None,
        "location_phone": None,
        "age_min": 6,
        "age_max": 99,
        "status": label("Programmé"),
        "attendancemode": label("Sur place"),
        "registration": json.dumps([{"type": "link", "value": "https://billetterie.fr"}]),
        "accessibility_label_fr": None,
    }
    event.update(overrides)
    return event


@pytest.fixture
def raw_sample():
    """Échantillon couvrant les cas limites rencontrés dans les vraies données."""
    return pd.DataFrame(
        [
            raw_event(),
            # label en texte simple, pas de lieu précis, département mal écrit et sans code postal
            raw_event(uid="2", title_fr="Atelier en ligne", attendancemode=json.dumps({"id": 2, "label": "En ligne"}),
                      location_name=None, location_address=None, location_postalcode=None,
                      location_department="HAUTE GARONNE", location_coordinates={"lon": 2.2, "lat": 48.7}),
            # valeurs manquantes partout + inscription avec value null + code postal à 4 chiffres
            raw_event(uid="3", title_fr="Visite du moulin", description_fr="Visite du moulin",
                      longdescription_fr=None, keywords_fr=None, conditions_fr=np.nan,
                      age_min=np.nan, age_max=121, attendancemode=None, location_postalcode="9230",
                      location_city="Contrazy", location_department="Ariège",
                      registration=json.dumps([{"type": "link", "value": "https://a.fr"},
                                               {"type": "phone", "value": None}])),
            # description longue : plusieurs chunks
            raw_event(uid="7", title_fr="Grand festival", longdescription_fr=LONG_TEXT,
                      firstdate_begin="2025-12-05T19:00:00+00:00", lastdate_end="2025-12-07T22:00:00+00:00",
                      location_postalcode="30000", location_city="Nîmes", location_department="Gard"),
            # événements à exclure
            raw_event(uid="4", status=label("Annulé")),
            raw_event(uid="5", status=label("Reporté")),
            raw_event(uid="6", title_fr=None, description_fr=None),
            raw_event(uid="8", title_fr="ANNULE - Visite du port"),
            raw_event(uid="9", location_postalcode="72400", location_department="Pyrénées-Orientales"),
            raw_event(uid="10", firstdate_begin="2026-03-15T00:00:00+00:00", lastdate_end="2026-03-14T00:00:00+00:00"),
            raw_event(uid="1"),  # uid en double
            raw_event(uid="11", updatedat="2025-01-01T00:00:00+00:00"),  # même contenu que uid 1, plus ancien
        ],
        columns=COLUMNS,
    )


@pytest.fixture
def expected_uids():
    return ["1", "2", "3", "7"]


@pytest.fixture(
    params=[
        "sample",
        pytest.param("api", marks=pytest.mark.integration),
    ]
)
def dataset(request):
    """(événements propres, chunks) construits depuis l'échantillon local ou depuis l'API réelle."""
    if request.param == "sample":
        raw = request.getfixturevalue("raw_sample")
    else:
        raw = fetch_events(start="2025-10-01", end="2026-10-29", limit=500)
    events, _ = prepare_events(raw)
    return events, build_chunks(events)
