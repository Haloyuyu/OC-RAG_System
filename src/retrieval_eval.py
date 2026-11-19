"""Évaluation de la recherche sur un jeu de test annoté à la main.

Deux modes de recherche sont comparés pour chaque requête :
  A : la question + les contraintes transformées en filtres de métadonnées
  B : la question seule (ce que fait aujourd'hui la recherche sémantique pure)
"""

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from open_agenda import is_empty
from vector_store import distance_km, metadata_filter, search_events

MODES = {"A": "question + filtres", "B": "question seule"}
RELEVANCE_LEVELS = {0: "hors sujet", 1: "partiellement pertinent", 2: "pertinent"}

ANNOTATION_COLUMNS = [
    "query_id", "question", "attendu", "uid", "titre", "dates", "lieu", "extrait",
    "mots-clés", "conditions", "âge", "lien", "pertinence", "commentaire",
]


# --- Jeu de requêtes ---

@dataclass
class TestQuery:
    id: str
    type: str
    question: str
    theme: str
    expected: str
    pool_keywords: str
    city: str | None = None
    departments: list = field(default_factory=list)
    near: dict | None = None
    period: tuple | None = None
    known_error: str | None = None

    def filters(self):
        """Contraintes -> arguments de `search_events` (mode A)."""
        filters = {}
        if self.city:
            filters["city"] = self.city
        if self.departments:
            filters["department"] = self.departments
        if self.near:
            filters["near"] = (self.near["lat"], self.near["lon"], self.near["radius_km"])
        if self.period:
            filters["start"], filters["end"] = self.period
        return filters

    def constraints_text(self):
        """Contraintes en clair, pour l'annotateur."""
        parts = [f"thème : {self.theme}"]
        if self.city:
            parts.append(f"ville : {self.city}")
        if self.departments:
            parts.append(f"département : {', '.join(self.departments)}")
        if self.near:
            parts.append(f"à moins de {self.near['radius_km']} km de {self.near['label']}")
        if self.period:
            parts.append(f"période : {self.period[0][:10]} au {self.period[1][:10]}")
        return " | ".join(parts)


def load_queries(path):
    """Renvoie (date de référence, liste de TestQuery)."""
    with open(path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    queries = []
    for q in spec["queries"]:
        c = q["constraints"]
        queries.append(TestQuery(
            id=q["id"], type=q["type"], question=q["question"], theme=c["theme"],
            expected=q["expected"], pool_keywords=q["pool_keywords"],
            city=c.get("city"), departments=c.get("departments", []), near=c.get("near"),
            period=tuple(c["period"]) if c.get("period") else None,
            known_error=q.get("known_error"),
        ))
    return spec["reference_date"], queries


# --- Événements de l'index ---

def event_table(store):
    """Une ligne par événement indexé : métadonnées + texte complet (tous ses chunks)."""
    events = {}
    for doc in store.docstore._dict.values():
        meta = doc.metadata
        event = events.setdefault(meta["uid"], {**meta, "text": ""})
        event["text"] += " " + doc.page_content
    df = pd.DataFrame(events.values()).drop(columns=["chunk_id", "chunk_index", "chunk_count"])
    return df.set_index("uid", drop=False)


def present(value):
    return not is_empty(value)

def paris_date(value):
    return pd.Timestamp(value).tz_convert("Europe/Paris").strftime("%Y-%m-%d")

def event_card(meta):
    """Fiche d'un événement : exactement ce que voient l'annotateur humain ET le juge RAGAS."""
    place = ", ".join(str(meta[k]) for k in ["location_name", "city", "department"] if present(meta.get(k)))
    fields = {
        "Titre": meta.get("title"),
        "Dates": f"{meta.get('daterange')} (du {paris_date(meta['start'])} au {paris_date(meta['end'])})",
        "Lieu": place,
        "Résumé": meta.get("description"),
        "Mots-clés": meta.get("keywords"),
        "Conditions": meta.get("conditions"),
        "Âge": " - ".join(str(int(meta[k])) for k in ["age_min", "age_max"] if present(meta.get(k))) or None,
    }
    return "\n".join(f"{k} : {v}" for k, v in fields.items() if present(v))


# --- Recherches et pool de candidats ---

def run_searches(store, queries, k=5):
    """Top k de chaque requête dans les deux modes : query_id, mode, rang, uid, score."""
    rows = []
    for q in queries:
        for mode, filters in [("A", q.filters()), ("B", {})]:
            for rank, (doc, score) in enumerate(search_events(store, q.question, k=k, **filters), start=1):
                rows.append({"query_id": q.id, "mode": mode, "rank": rank,
                             "uid": doc.metadata["uid"], "score": round(float(score), 4)})
    return pd.DataFrame(rows)


def keyword_candidates(events, query, n=3):
    """Candidats trouvés hors de notre système : mots-clés + contraintes (pooling)."""
    keep = metadata_filter(**query.filters())
    pattern = re.compile(query.pool_keywords, re.IGNORECASE)
    subset = events[events["text"].str.contains(pattern)]
    matches = [
        (len(pattern.findall(meta["text"])), meta["start"], meta["uid"])
        for meta in subset.to_dict("records")
        if keep(meta)
    ]
    matches.sort(key=lambda m: (-m[0], m[1], m[2]))
    return [uid for _, _, uid in matches[:n]]


def build_pool(runs, events, queries, n_keyword=3):
    """Union des résultats A, B et mots-clés : chaque paire (requête, événement) à juger une fois."""
    sources = {}
    for row in runs.itertuples():
        sources.setdefault((row.query_id, row.uid), []).append(f"{row.mode}{row.rank}")
    for q in queries:
        for uid in keyword_candidates(events, q, n_keyword):
            sources.setdefault((q.id, uid), []).append("mots-clés")
    return pd.DataFrame(
        [{"query_id": qid, "uid": uid, "sources": ", ".join(src)} for (qid, uid), src in sources.items()]
    )


def write_annotation_sheet(pool, events, queries, path, seed=0):
    """Fiche à remplir dans Excel : ordre mélangé, sans rang ni source (annotation à l'aveugle)."""
    by_id = {q.id: q for q in queries}
    rows = []
    for row in pool.itertuples():
        meta, q = events.loc[row.uid].to_dict(), by_id[row.query_id]
        rows.append({
            "query_id": q.id, "question": q.question, "attendu": q.constraints_text(), "uid": row.uid,
            "titre": meta["title"],
            "dates": f"{meta['daterange']} (du {paris_date(meta['start'])} au {paris_date(meta['end'])})",
            "lieu": ", ".join(str(meta[k]) for k in ["location_name", "city", "department"] if present(meta.get(k))),
            "extrait": str(meta["description"])[:300] if present(meta.get("description")) else "",
            "mots-clés": meta["keywords"] if present(meta.get("keywords")) else "",
            "conditions": meta["conditions"] if present(meta.get("conditions")) else "",
            "âge": " - ".join(str(int(meta[k])) for k in ["age_min", "age_max"] if present(meta.get(k))),
            "lien": meta["url"],
            "pertinence": "", "commentaire": "",
        })
    sheet = pd.DataFrame(rows, columns=ANNOTATION_COLUMNS)
    sheet = sheet.sample(frac=1, random_state=seed).sort_values("query_id", kind="stable")
    sheet.to_csv(path, sep=";", index=False, encoding="utf-8-sig")  # ; et BOM : ouverture directe dans Excel
    return sheet


def detect_separator(path):
    """« ; » à la génération, mais un tableur peut réenregistrer avec « , » : on lit l'en-tête."""
    with open(path, encoding="utf-8-sig") as f:
        header = f.readline()
    return ";" if header.count(";") >= header.count(",") else ","

def read_annotations(path):
    """Annotations remplies : query_id, uid, pertinence (0/1/2), commentaire."""
    sheet = pd.read_csv(path, sep=detect_separator(path), encoding="utf-8-sig", dtype={"uid": str})
    filled = sheet["pertinence"].notna()
    invalid = filled & ~sheet["pertinence"].isin(RELEVANCE_LEVELS)
    if invalid.any():
        raise ValueError(f"Pertinence invalide (attendu 0, 1 ou 2) : lignes {list(sheet.index[invalid] + 2)}")
    sheet["pertinence"] = sheet["pertinence"].astype("Int64")
    return sheet[["query_id", "uid", "pertinence", "commentaire"]]


# --- Contraintes ---

def check_constraints(meta, query):
    """Respect de chaque contrainte structurée : True / False, ou None si la requête n'en a pas."""
    geo = None
    if query.city or query.departments or query.near:
        geo = True
        if query.city:
            geo &= (meta.get("city") or "").lower() == query.city.lower()
        if query.departments:
            geo &= meta.get("department") in query.departments
        if query.near:
            geo &= present(meta.get("latitude")) and distance_km(
                query.near["lat"], query.near["lon"], meta["latitude"], meta["longitude"]
            ) <= query.near["radius_km"]
    temporal = None
    if query.period:
        temporal = metadata_filter(start=query.period[0], end=query.period[1])(meta)
    return {"géographique": geo, "temporelle": temporal}


def constraint_checks(runs, events, queries):
    """Une ligne par résultat retourné, avec le respect de chaque contrainte."""
    by_id = {q.id: q for q in queries}
    rows = []
    for row in runs.itertuples():
        checks = check_constraints(events.loc[row.uid].to_dict(), by_id[row.query_id])
        rows.append({"query_id": row.query_id, "mode": row.mode, "rank": row.rank, "uid": row.uid, **checks})
    return pd.DataFrame(rows)


def constraint_summary(checks, annotations=None):
    """Taux de respect par mode et par type de contrainte (la thématique vient des annotations : note >= 1)."""
    df = checks.copy()
    if annotations is not None:
        df = df.merge(annotations[["query_id", "uid", "pertinence"]], on=["query_id", "uid"], how="left")
        df["thématique"] = (df["pertinence"] >= 1).where(df["pertinence"].notna())
    rows = []
    for mode, group in df.groupby("mode"):
        for constraint in ["géographique", "temporelle", "thématique"]:
            if constraint not in group:
                continue
            values = group[constraint].dropna().astype(bool)
            rows.append({"mode": f"{mode} — {MODES[mode]}", "contrainte": constraint,
                         "résultats concernés": len(values),
                         "respect": round(values.mean(), 3) if len(values) else None})
    return pd.DataFrame(rows).pivot(index="contrainte", columns="mode", values="respect")


# --- Métriques de pertinence ---

def dcg(relevances):
    return sum(rel / np.log2(i + 2) for i, rel in enumerate(relevances))

def average_precision(binary):
    """Formule de la précision du contexte RAGAS : moyenne des précision@k aux rangs pertinents."""
    hits, total = 0, 0.0
    for k, relevant in enumerate(binary, start=1):
        if relevant:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0

def metric_names(k):
    return [f"précision@{k} stricte", f"précision@{k} large", f"rappel@{k} stricte", f"rappel@{k} large",
            f"nDCG@{k}", "RR", "AP (formule RAGAS)"]

def retrieval_metrics(runs, annotations, queries, k=5):
    """Par requête et par mode : précision@k et rappel@k, stricts (=2) et larges (>=1), nDCG@k, RR, AP.

    Rappel@k = pertinents dans le top k / pertinents connus de la requête (tout le pool annoté, y compris
    ceux trouvés par l'autre mode ou par les mots-clés). Non défini (NaN) si la requête n'en a aucun.
    """
    judged = annotations.dropna(subset=["pertinence"])
    rel = {(r.query_id, r.uid): int(r.pertinence) for r in judged.itertuples()}
    by_id = {q.id: q for q in queries}
    rows = []
    for (qid, mode), group in runs.groupby(["query_id", "mode"]):
        group = group.sort_values("rank").head(k)
        rels = [rel.get((qid, uid)) for uid in group["uid"]]
        known = [r for r in rels if r is not None]
        row = {"query_id": qid, "type": by_id[qid].type, "mode": mode, "jugés": f"{len(known)}/{len(rels)}"}
        if len(known) < len(rels):
            # requête pas (entièrement) annotée : exclue des moyennes plutôt que comptée comme un échec
            rows.append({**row, **dict.fromkeys(metric_names(k), np.nan),
                         "score 1er résultat": group["score"].iloc[0]})
            continue
        pool_rels = [v for (q, _), v in rel.items() if q == qid]
        n_strict, n_large = sum(v == 2 for v in pool_rels), sum(v >= 1 for v in pool_rels)
        ideal = sorted(pool_rels, reverse=True)[:k]
        strict = [r == 2 for r in known]
        large = [r >= 1 for r in known]
        first = next((i for i, r in enumerate(known, start=1) if r == 2), None)
        rows.append({
            **row,
            f"précision@{k} stricte": sum(strict) / k,
            f"précision@{k} large": sum(large) / k,
            f"rappel@{k} stricte": sum(strict) / n_strict if n_strict else np.nan,
            f"rappel@{k} large": sum(large) / n_large if n_large else np.nan,
            f"nDCG@{k}": dcg(known) / dcg(ideal) if dcg(ideal) > 0 else np.nan,
            "RR": 1 / first if first else 0.0,
            "AP (formule RAGAS)": average_precision(strict),
            "score 1er résultat": group["score"].iloc[0] if len(group) else np.nan,
            "pertinents connus": n_strict,
        })
    return pd.DataFrame(rows).set_index(["query_id", "mode"])

def metrics_by_k(runs, annotations, queries, ks=(1, 3, 5), exclude=("sans réponse",)):
    """Moyennes par mode pour plusieurs k (requêtes des types `exclude` écartées : aucun pertinent par construction)."""
    tables = []
    for k in ks:
        m = retrieval_metrics(runs, annotations, queries, k=k)
        m = m[~m["type"].isin(exclude)]
        means = m.groupby("mode")[[f"précision@{k} stricte", f"rappel@{k} stricte", f"rappel@{k} large", f"nDCG@{k}"]].mean()
        means.columns = ["précision stricte", "rappel strict", "rappel large", "nDCG"]
        tables.append(means.assign(k=k))
    return pd.concat(tables).reset_index().set_index(["k", "mode"]).sort_index()


# --- Comparaison de juges ---

def keyword_judge(pool, events, queries):
    """L'ancienne méthode : pertinent si le texte contient les mots-clés attendus."""
    by_id = {q.id: q for q in queries}
    return pd.Series([
        int(bool(re.search(by_id[r.query_id].pool_keywords, event_card(events.loc[r.uid].to_dict()), re.IGNORECASE)))
        for r in pool.itertuples()
    ], index=pool.index)

def agreement(human, judge):
    """Accord entre deux jugements binaires (1 = pertinent)."""
    human, judge = np.asarray(human, dtype=int), np.asarray(judge, dtype=int)
    tn, fp, fn, tp = confusion_matrix(human, judge, labels=[0, 1]).ravel()
    return pd.Series({
        "paires": len(human),
        "accord": round(float((human == judge).mean()), 3),
        "kappa de Cohen": round(float(cohen_kappa_score(human, judge)), 3) if len(set(human) | set(judge)) > 1 else np.nan,
        "vrais pertinents": int(tp), "vrais non pertinents": int(tn),
        "faux pertinents (juge trop indulgent)": int(fp), "faux non pertinents (juge trop sévère)": int(fn),
    })

def ragas_grade(score):
    """Score ContextRelevance (moyenne de deux notes 0/1/2, ramenée dans [0, 1]) -> note 0/1/2.

    0,75 et 1 : au moins un prompt dit « pertinent » et l'autre au moins « partiel ».
    """
    if score is None or np.isnan(score):
        return None
    return 2 if score >= 0.75 else 1 if score >= 0.5 else 0

def graded_agreement(human, judge):
    """Accord sur l'échelle 0/1/2 : un écart de 2 crans pèse plus qu'un écart de 1 (kappa pondéré)."""
    human, judge = np.asarray(human, dtype=int), np.asarray(judge, dtype=int)
    rho, _ = spearmanr(human, judge)
    return pd.Series({
        "paires": len(human),
        "même note": round(float((human == judge).mean()), 3),
        "écart d'au plus 1 cran": round(float((np.abs(human - judge) <= 1).mean()), 3),
        "kappa pondéré (quadratique)": round(float(cohen_kappa_score(human, judge, weights="quadratic")), 3),
        "rho de Spearman": round(float(rho), 3),
    })

def rank_correlation(x, y):
    """Corrélation de Spearman : les deux mesures classent-elles les requêtes dans le même ordre ?"""
    rho, p_value = spearmanr(x, y)
    return pd.Series({"rho de Spearman": round(float(rho), 3), "p-value": round(float(p_value), 4)})
