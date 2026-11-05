"""Évaluation de la recherche sémantique sur des questions types."""

import re
import time
from dataclasses import dataclass, field

import pandas as pd

from vector_store import metadata_filter, search_events


@dataclass
class EvalQuery:
    question: str
    relevant: str                    # regex : un résultat est pertinent s'il la contient
    filters: dict = field(default_factory=dict)


EVAL_QUERIES = [
    EvalQuery("Un concert de jazz", r"jazz"),
    EvalQuery("Une activité ou un atelier pour les enfants", r"enfant|famille|jeune public|\d+ ?(à|-) ?\d+ ans"),
    EvalQuery("Une randonnée pédestre en montagne", r"randonn"),
    EvalQuery("Un marché de producteurs locaux", r"march[ée]"),
    EvalQuery("Une exposition d'art contemporain", r"expo"),
    EvalQuery("Une visite guidée du patrimoine historique", r"visite"),
    EvalQuery("Un atelier pour m'aider à trouver un emploi", r"emploi|recrut|job|métier|candidat"),
    EvalQuery("Une pièce de théâtre", r"th[ée][âa]tr"),
    EvalQuery("Une dégustation de vins", r"\bvins?\b|vign|œno|oeno|vigneron"),
    EvalQuery("Une projection de film", r"film|cin[ée]|projection|documentaire"),
    EvalQuery("Observer les étoiles", r"astro|étoile|ciel|planét"),
    EvalQuery("Un cours de yoga ou de relaxation", r"yoga|relaxation|méditation|sophro|bien-être"),
    EvalQuery("Un spectacle de cirque", r"cirque"),
    EvalQuery("Un atelier d'initiation à l'informatique", r"num[ée]rique|informatique|ordinateur|internet"),
    EvalQuery("Un concert à Toulouse", r"concert|musique", {"city": "Toulouse"}),
    EvalQuery("Une sortie nature dans le Gard en décembre 2025", r"nature|balade|randonn|sentier|forêt|jardin|oiseau",
              {"department": "Gard", "start": "2025-12-01", "end": "2025-12-31T23:59:59"}),
]


def event_text(meta, content=""):
    """Texte servant à juger la pertinence : titre, résumé, mots-clés et chunk trouvé."""
    return " ".join(str(meta.get(k) or "") for k in ["title", "description", "keywords"]) + " " + content

def is_relevant(query, doc):
    return re.search(query.relevant, event_text(doc.metadata, doc.page_content), re.IGNORECASE) is not None

def base_rate(query, chunks):
    """Part des événements pertinents si on tirait au hasard parmi ceux qui respectent les filtres."""
    keep = metadata_filter(**query.filters) if query.filters else (lambda meta: True)
    events = {}
    for c in chunks:
        if keep(c.metadata):
            events[c.metadata["uid"]] = events.get(c.metadata["uid"], False) or is_relevant(query, c)
    return sum(events.values()) / max(len(events), 1)

def evaluate_search(store, chunks, queries=EVAL_QUERIES, k=5):
    """Une ligne par question : précision@k, rang du 1er pertinent, respect des filtres, gain vs hasard."""
    rows = []
    for query in queries:
        t0 = time.perf_counter()
        results = search_events(store, query.question, k=k, **query.filters)
        latency = time.perf_counter() - t0

        relevant = [is_relevant(query, doc) for doc, _ in results]
        first = relevant.index(True) + 1 if any(relevant) else None
        keep = metadata_filter(**query.filters) if query.filters else (lambda meta: True)
        rate = base_rate(query, chunks)
        precision = sum(relevant) / k

        rows.append({
            "question": query.question,
            f"précision@{k}": precision,
            "rang 1er pertinent": first,
            "RR": 1 / first if first else 0.0,
            "filtres respectés": all(keep(doc.metadata) for doc, _ in results),
            "hasard": round(rate, 3),
            "gain vs hasard": round(precision / rate, 1) if rate else None,
            "latence (s)": round(latency, 2),
            "1er résultat": f"{results[0][0].metadata['title']} ({results[0][0].metadata['city']})" if results else None,
        })
    return pd.DataFrame(rows).set_index("question")

def summarize(results, k=5):
    return pd.Series({
        f"précision@{k} moyenne": round(results[f"précision@{k}"].mean(), 3),
        "MRR": round(results["RR"].mean(), 3),
        f"questions avec ≥1 pertinent dans le top {k}": f"{results['rang 1er pertinent'].notna().sum()}/{len(results)}",
        "filtres toujours respectés": bool(results["filtres respectés"].all()),
        "précision du hasard moyenne": round(results["hasard"].mean(), 3),
    })
