"""Chargement, audit et nettoyage des événements OpenAgenda."""

import html
import json
import re
import unicodedata

import pandas as pd
import requests

BASE_URL = "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/evenements-publics-openagenda"

COLUMNS = [
    # identité / texte
    "uid", "title_fr", "description_fr", "longdescription_fr", "keywords_fr",
    "conditions_fr", "originagenda_title", "canonicalurl",
    # dates
    "daterange_fr", "firstdate_begin", "lastdate_end", "updatedat",
    # lieu
    "location_name", "location_address", "location_postalcode", "location_city",
    "location_department", "location_coordinates", "location_website", "location_phone",
    # infos pratiques
    "age_min", "age_max", "status", "attendancemode", "registration",
    "accessibility_label_fr",
]

# Préfixe de code postal -> département d'Occitanie
OCCITANIE_DEPARTMENTS = {
    "09": "Ariège", "11": "Aude", "12": "Aveyron", "30": "Gard", "31": "Haute-Garonne",
    "32": "Gers", "34": "Hérault", "46": "Lot", "48": "Lozère", "65": "Hautes-Pyrénées",
    "66": "Pyrénées-Orientales", "81": "Tarn", "82": "Tarn-et-Garonne",
}

# Variantes rencontrées dans les données (sans accents, en minuscules)
DEPARTMENT_ALIASES = {
    "erau": "Hérault",                      # occitan
    "haute pyrenees": "Hautes-Pyrénées",
    "tarn garonne": "Tarn-et-Garonne",
}

# Rectangle englobant l'Occitanie, avec une marge
OCCITANIE_LAT = (42.3, 45.1)
OCCITANIE_LON = (-0.4, 4.9)

EXCLUDED_STATUSES = ["Annulé", "Reporté"]

# "ANNULE - ...", "Concert d'orgue - Annulé", mais pas "annulé en cas de pluie"
CANCELLED_TITLE = re.compile(
    r"\bannul[ée]e?s?\b(?! en cas)|reprogramm[ée]e?s? à une date ultérieure", re.IGNORECASE
)

# OpenAgenda code "pas d'âge maximum" avec 99 ou 121
NO_MAX_AGE = 99

LONG_EVENT_DAYS = 365


# --- 1. Chargement depuis l'API Opendatasoft (miroir OpenAgenda, sans clé) ---

def fetch_events(region="Occitanie", start="2025-01-01", end="2026-10-29", limit=None):
    """Télécharge les événements de `region` qui chevauchent la fenêtre [start, end]."""
    params = {
        "refine": f"location_region:{region}",
        "where": f"lastdate_end >= date'{start}' AND firstdate_begin <= date'{end}'",
        "select": ",".join(COLUMNS),
    }
    if limit is not None:
        params["limit"] = limit

    resp = requests.get(f"{BASE_URL}/exports/json", params=params, timeout=300)
    resp.raise_for_status()
    return pd.DataFrame(resp.json(), columns=COLUMNS)


# --- 2. Décodage des colonnes JSON texte ---

def is_empty(value):
    """True pour None, NaN, pd.NA, chaîne vide ou liste vide."""
    if isinstance(value, (list, dict)):
        return len(value) == 0
    return value is None or pd.isna(value) or value == ""

def label_fr(value):
    """Extrait le libellé français d'un champ JSON {id, label: str | {fr: ...}}."""
    if is_empty(value):
        return None
    label = json.loads(value).get("label")
    if isinstance(label, dict):
        return label.get("fr")
    return label

def registration_links(value):
    """Retourne la liste des liens/contacts d'inscription."""
    if is_empty(value):
        return []
    return [str(r["value"]) for r in json.loads(value) if r.get("value")]

def decode_columns(df):
    """Convertit les colonnes JSON texte en valeurs Python lisibles."""
    df = df.copy()
    df["status"] = df["status"].map(label_fr)                  # "Programmé", "Annulé", ...
    df["attendancemode"] = df["attendancemode"].map(label_fr)  # "Sur place", "En ligne", "Mixte"
    df["registration"] = df["registration"].map(registration_links)
    return df


# --- 3. Normalisation des valeurs ---

def clean_text(text):
    """Retire HTML, entités (&amp;, &nbsp;...) et marqueurs Markdown ; normalise les espaces."""
    if is_empty(text):
        return ""
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = html.unescape(text)
    text = re.sub(r"\[([^\]]*)\]\(https?://[^)]*\)", r"\1", text)  # [lien](url) -> lien
    text = re.sub(r"\*\*|__|^#+\s*", "", text, flags=re.MULTILINE)
    return re.sub(r"\s+", " ", text).strip()

def fold(text):
    """Minuscules, sans accents ni ponctuation : 'HAUTE GARONNE' == 'Haute-Garonne'."""
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    text = re.sub(r"\b(et|de|la)\b", " ", text.lower())
    return re.sub(r"[^a-z0-9]+", " ", text).strip()

_DEPARTMENTS_BY_NAME = {fold(name): name for name in OCCITANIE_DEPARTMENTS.values()} | DEPARTMENT_ALIASES

def normalize_postalcode(value):
    """'31000' -> '31000', '9230' -> '09230', 'LARREULE 65700' -> '65700', sinon None."""
    if is_empty(value):
        return None
    match = re.search(r"\b\d{4,5}\b", str(value))
    return match.group().zfill(5) if match else None

def normalize_department(postalcode, department):
    """Le code postal fait foi ; à défaut, on reconnaît le nom du département."""
    if not is_empty(postalcode):
        return OCCITANIE_DEPARTMENTS.get(postalcode[:2])
    if is_empty(department):
        return None
    return _DEPARTMENTS_BY_NAME.get(fold(department))

def coordinates(value):
    """(lat, lon) si les coordonnées tombent en Occitanie, sinon (None, None)."""
    if not isinstance(value, dict):
        return None, None
    lat, lon = value.get("lat"), value.get("lon")
    if lat is None or lon is None:
        return None, None
    if OCCITANIE_LAT[0] <= lat <= OCCITANIE_LAT[1] and OCCITANIE_LON[0] <= lon <= OCCITANIE_LON[1]:
        return float(lat), float(lon)
    return None, None

def normalize_events(df):
    """Nettoie les valeurs sans retirer de lignes."""
    df = df.copy()
    for col in ["title_fr", "description_fr", "longdescription_fr", "conditions_fr"]:
        df[col] = df[col].map(clean_text).replace("", None)
    df["keywords_fr"] = df["keywords_fr"].map(
        lambda kws: [clean_text(k) for k in kws if clean_text(k)] if isinstance(kws, list) else []
    )

    df["location_postalcode"] = df["location_postalcode"].map(normalize_postalcode)
    df["location_department"] = [
        normalize_department(pc, dep) for pc, dep in zip(df["location_postalcode"], df["location_department"])
    ]
    df["latitude"], df["longitude"] = zip(*df["location_coordinates"].map(coordinates)) if len(df) else ([], [])

    df["age_min"] = df["age_min"].where(df["age_min"] > 0)
    df["age_max"] = df["age_max"].where(df["age_max"] < NO_MAX_AGE)

    df["firstdate_begin"] = pd.to_datetime(df["firstdate_begin"], utc=True, errors="coerce")
    df["lastdate_end"] = pd.to_datetime(df["lastdate_end"], utc=True, errors="coerce")
    df["updatedat"] = pd.to_datetime(df["updatedat"], utc=True, errors="coerce")
    return df


# --- 4. Nettoyage : règles de suppression ---

def _outside_region(df):
    return df["location_postalcode"].notna() & df["location_department"].isna()

def _invalid_dates(df):
    return (
        df["firstdate_begin"].isna() | df["lastdate_end"].isna()
        | (df["firstdate_begin"] > df["lastdate_end"])
    )

def _content_duplicates(df):
    """Même événement publié dans plusieurs agendas (uid différents) : on garde le plus récent."""
    key = pd.DataFrame({
        "title": df["title_fr"].fillna("").map(fold),
        "start": df["firstdate_begin"],
        "place": df["location_name"].fillna("").map(fold),
        "description": df["description_fr"].fillna("").map(fold),
    })
    order = df["updatedat"].sort_values(ascending=False).index
    return key.loc[order].duplicated().reindex(df.index)

CLEANING_RULES = {
    "Statut annulé ou reporté": lambda df: df["status"].isin(EXCLUDED_STATUSES),
    "Sans titre en français": lambda df: df["title_fr"].isna(),
    "Titre annonçant une annulation": lambda df: df["title_fr"].fillna("").str.contains(CANCELLED_TITLE),
    "Code postal hors Occitanie": _outside_region,
    "Dates invalides": _invalid_dates,
    "uid en double": lambda df: df["uid"].duplicated(),
    "Doublon publié sur plusieurs agendas": _content_duplicates,
}

def clean_events(df):
    """Applique les règles dans l'ordre. Renvoie (df propre, nb de lignes retirées par règle)."""
    removed = {}
    for rule, select in CLEANING_RULES.items():
        mask = select(df)
        removed[rule] = int(mask.sum())
        df = df[~mask]
    return df.reset_index(drop=True), pd.Series(removed, name="lignes retirées")

def prepare_events(raw_df):
    """Pipeline complet : DataFrame brut de l'API -> (DataFrame propre, rapport de nettoyage)."""
    return clean_events(normalize_events(decode_columns(raw_df)))


# --- 5. Audit qualité ---

def audit_events(df):
    """Compte les anomalies d'un DataFrame décodé (avant ou après nettoyage)."""
    n = len(df)
    start = pd.to_datetime(df["firstdate_begin"], utc=True, errors="coerce")
    end = pd.to_datetime(df["lastdate_end"], utc=True, errors="coerce")
    postalcodes = df["location_postalcode"].map(normalize_postalcode)
    lat_lon = df["location_coordinates"].map(coordinates) if "latitude" not in df else list(
        zip(df["latitude"], df["longitude"])
    )
    longdesc = df["longdescription_fr"].fillna("").astype(str)
    title = df["title_fr"].fillna("").astype(str)

    checks = {
        "Titre manquant": df["title_fr"].map(is_empty),
        "Description courte manquante": df["description_fr"].map(is_empty),
        "Description longue manquante": df["longdescription_fr"].map(is_empty),
        "Ville manquante": df["location_city"].map(is_empty),
        "Statut annulé ou reporté": df["status"].isin(EXCLUDED_STATUSES),
        "Titre annonçant une annulation": title.str.contains(CANCELLED_TITLE),
        "Département non normalisé": ~df["location_department"].isin(OCCITANIE_DEPARTMENTS.values()),
        "Code postal manquant ou illisible": postalcodes.isna(),
        "Code postal hors Occitanie": postalcodes.notna() & ~postalcodes.str[:2].isin(OCCITANIE_DEPARTMENTS),
        "Coordonnées hors Occitanie": pd.Series([is_empty(lat) for lat, _ in lat_lon], index=df.index, dtype=bool),
        "Dates illisibles ou début > fin": start.isna() | end.isna() | (start > end),
        f"Durée > {LONG_EVENT_DAYS} jours (info)": (end - start).dt.days > LONG_EVENT_DAYS,
        f"Âge max >= {NO_MAX_AGE} (= sans limite)": df["age_max"] >= NO_MAX_AGE,
        "HTML ou entités dans la description": longdesc.str.contains(r"<[a-zA-Z/]|&[a-z]+;|&#\d+;"),
        "uid en double": df["uid"].duplicated(),
        "Doublon publié sur plusieurs agendas": _content_duplicates(
            df.assign(firstdate_begin=start, updatedat=pd.to_datetime(df["updatedat"], utc=True, errors="coerce"))
        ),
    }
    report = pd.DataFrame({"nb": {name: int(mask.sum()) for name, mask in checks.items()}})
    report["%"] = (100 * report["nb"] / max(n, 1)).round(2)
    return report
