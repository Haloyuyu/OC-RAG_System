"""Découpage des événements en chunks LangChain, avec leurs métadonnées."""

import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from open_agenda import fold, is_empty

CHUNK_SIZE = 1000     # caractères de corps de texte par chunk (hors en-tête)
CHUNK_OVERLAP = 150   # caractères répétés entre deux chunks consécutifs

METADATA_KEYS = [
    "chunk_id", "chunk_index", "chunk_count",
    "uid", "title", "start", "end", "daterange",
    "location_name", "address", "city", "postalcode", "department", "latitude", "longitude",
    "description", "keywords", "conditions", "age_min", "age_max",
    "attendance_mode", "status", "registration", "url",
]


def none_if_empty(value):
    return None if is_empty(value) else value

def iso(value):
    return None if is_empty(value) else pd.Timestamp(value).isoformat()

def age_text(age_min, age_max):
    if not is_empty(age_min) and not is_empty(age_max):
        return f"de {int(age_min)} à {int(age_max)} ans"
    if not is_empty(age_min):
        return f"à partir de {int(age_min)} ans"
    if not is_empty(age_max):
        return f"jusqu'à {int(age_max)} ans"
    return None

def location_text(row):
    parts = [row["location_name"], row["location_address"], row["location_city"], row["location_department"]]
    return ", ".join(str(p) for p in parts if not is_empty(p))

def format_fields(fields):
    return "\n".join(f"{k} : {v}" for k, v in fields.items() if not is_empty(v))


def event_header(row):
    """Identité de l'événement, répétée en tête de chaque chunk."""
    return format_fields({
        "Titre": row["title_fr"],
        "Dates": row["daterange_fr"],
        "Lieu": location_text(row),
    })

def event_body(row):
    """Contenu à découper. Les URL sont gardées en métadonnées : elles n'ont pas de sens pour l'embedding."""
    summary = row["description_fr"]
    if not is_empty(summary) and fold(summary) == fold(row["title_fr"]):
        summary = None  # résumé identique au titre : aucune information en plus
    return format_fields({
        "Résumé": summary,
        "Description": row["longdescription_fr"],
        "Mots-clés": ", ".join(row["keywords_fr"]),
        "Organisateur": row["originagenda_title"],
        "Conditions": row["conditions_fr"],
        "Âge": age_text(row["age_min"], row["age_max"]),
        "Mode": row["attendancemode"],
        "Statut": row["status"],
        "Accessibilité": row["accessibility_label_fr"],
        "Inscription": "sur inscription" if row["registration"] else None,
    })

def event_metadata(row):
    """Métadonnées de l'événement : types simples uniquement (str, int, float, None)."""
    return {
        "uid": str(row["uid"]),
        "title": row["title_fr"],
        "start": iso(row["firstdate_begin"]),
        "end": iso(row["lastdate_end"]),
        "daterange": none_if_empty(row["daterange_fr"]),
        "location_name": none_if_empty(row["location_name"]),
        "address": none_if_empty(row["location_address"]),
        "city": none_if_empty(row["location_city"]),
        "postalcode": none_if_empty(row["location_postalcode"]),
        "department": none_if_empty(row["location_department"]),
        "latitude": none_if_empty(row["latitude"]),
        "longitude": none_if_empty(row["longitude"]),
        "description": none_if_empty(row["description_fr"]),
        "keywords": ", ".join(row["keywords_fr"]) or None,
        "conditions": none_if_empty(row["conditions_fr"]),
        "age_min": None if is_empty(row["age_min"]) else int(row["age_min"]),
        "age_max": None if is_empty(row["age_max"]) else int(row["age_max"]),
        "attendance_mode": none_if_empty(row["attendancemode"]),
        "status": none_if_empty(row["status"]),
        "registration": " | ".join(row["registration"]) or None,
        "url": none_if_empty(row["canonicalurl"]),
    }


def make_splitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    # coupe d'abord entre les champs, puis entre les phrases, puis entre les mots
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
        keep_separator="end",
    )

def split_event(row, splitter):
    """Découpe un événement en chunks : en-tête + morceau de corps."""
    header = event_header(row)
    parts = splitter.split_text(event_body(row)) or [""]
    metadata = event_metadata(row)
    return [
        Document(
            page_content=f"{header}\n{part}".strip(),
            metadata={
                "chunk_id": f"{metadata['uid']}-{i}",
                "chunk_index": i,
                "chunk_count": len(parts),
                **metadata,
            },
        )
        for i, part in enumerate(parts)
    ]

def build_chunks(df, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    splitter = make_splitter(chunk_size, chunk_overlap)
    return [chunk for _, row in df.iterrows() for chunk in split_event(row, splitter)]
