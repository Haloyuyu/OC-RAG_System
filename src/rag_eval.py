"""Évaluation de la chaîne RAG complète : réponses en cache, critères extraits, filtrage par le LLM, RAGAS."""

import dataclasses
import hashlib
import inspect
import json
import os
import re
import time
from datetime import date

import numpy as np
import pandas as pd

from chatbot import (
    ANSWER_PROMPT, CHAT_MODEL, DEFAULT_RADIUS_KM, EXTRACTION_PROMPT, TRIAGE_PROMPT, EventChatbot, event_context,
)
from open_agenda import OCCITANIE_DEPARTMENTS, fold
from retrieval_eval import check_constraints

# Cas ajoutés aux 15 requêtes du jeu de test
# (`based_on` + `constraints` : contraintes attendues, pour vérifier les réponses comme celles du jeu de test)
EXTRA_CASES = [
    {"id": "Q01-suivi", "type": "suivi de conversation",
     "turns": ["Je cherche un concert de jazz", "Et à Montpellier ?"],
     "based_on": "Q01", "constraints": {"city": "Montpellier"},
     "note": "La 2e question n'a de sens qu'avec la 1re : teste la mémoire de la conversation."},
    {"id": "Q02-piège", "type": "piège de titre", "today": "2026-03-01",
     "turns": ["Une dégustation de vins"],
     "based_on": "Q02", "constraints": {},
     "note": "Erreur 1 rejouée au 1er mars, quand la pièce « Dégustation de vin… » (7 mars) est encore à venir."},
]


def build_cases(queries, reference_date, extra=EXTRA_CASES):
    cases = [{"id": q.id, "type": q.type, "today": reference_date, "turns": [q.question]} for q in queries]
    return cases + [{"today": reference_date, **case} for case in extra]


def prompt_text(prompt):
    """Texte des messages d'un prompt. Pas `repr()` : il change d'un processus à l'autre (ordre d'un ensemble)."""
    return "\n".join(f"{type(m).__name__}: {m.prompt.template if hasattr(m, 'prompt') else m.variable_name}"
                     for m in prompt.messages)


def chain_version(model=CHAT_MODEL):
    """Empreinte des prompts, du format des fiches et du modèle : modifier l'un d'eux invalide les réponses en cache."""
    prompts = [prompt_text(p) for p in (EXTRACTION_PROMPT, TRIAGE_PROMPT, ANSWER_PROMPT)]
    text = "\n".join([model, *prompts, inspect.getsource(event_context)])
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def case_key(case, version):
    return hashlib.sha256(json.dumps([version, case["today"], case["turns"]], ensure_ascii=False).encode()).hexdigest()


def answer_record(case, answer, seconds):
    return {
        "id": case["id"], "type": case["type"], "today": case["today"], "turns": case["turns"],
        "request": answer.request.model_dump(mode="json"),
        "criteria": answer.criteria,
        "events": [{"uid": doc.metadata["uid"], "title": doc.metadata["title"], "city": doc.metadata.get("city"),
                    "url": doc.metadata.get("url"), "score": round(float(score), 4),
                    "context": event_context(i, doc),
                    # verdict du tri (absent des réponses v1 et v2, qui n'avaient pas de tri séparé)
                    "kept": answer.verdicts.get(doc.metadata["uid"], (True, None))[0],
                    "reason": answer.verdicts.get(doc.metadata["uid"], (True, None))[1]}
                   for i, (doc, score) in enumerate(answer.events, 1)],
        "answer": answer.text,
        "seconds": round(seconds, 1),
    }


def run_cases(cases, cache_path, bot_factory, version=None, show_progress=False):
    """Pose chaque cas au chatbot (toutes ses questions, dans l'ordre) et garde la dernière réponse.

    Les réponses sont mises en cache : relancer ne rappelle pas le LLM tant que prompts et modèle sont inchangés.
    `bot_factory(today)` fabrique un chatbot neuf (sans historique) pour chaque cas.
    """
    version = version or chain_version()
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
    records = []
    for case in cases:
        key = case_key(case, version)
        if key not in cache:
            bot = bot_factory(date.fromisoformat(case["today"]))
            for turn in case["turns"]:
                start = time.perf_counter()
                answer = bot.ask(turn)
                seconds = time.perf_counter() - start  # temps de la dernière question seulement
            cache[key] = answer_record(case, answer, seconds)
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False, indent=1)
            if show_progress:
                print(f"{case['id']} : {seconds:.0f} s", flush=True)
        records.append(cache[key])
    return records


def default_bot_factory(store):
    return lambda today: EventChatbot(store, today=today)


# --- Critères extraits face aux contraintes écrites à la main ---

def _geo_expected(q):
    if q.city:
        return f"commune {q.city}"
    if q.near:
        return f"{q.near['radius_km']} km autour de {q.near['label']}"
    if q.departments:
        return "départements " + ", ".join(sorted(q.departments))
    return "aucun"


def _geo_extracted(req):
    departments = set(req.get("departments") or [])
    if departments == set(OCCITANIE_DEPARTMENTS.values()):
        departments = set()  # toute l'Occitanie = aucune restriction (même règle que le chatbot)
    parts = []
    if req.get("city"):
        parts.append(f"commune {req['city']}")
    if req.get("near_city"):
        parts.append(f"{req.get('radius_km') or DEFAULT_RADIUS_KM} km autour de {req['near_city']}")
    if departments:
        parts.append("départements " + ", ".join(sorted(departments)))
    return " + ".join(parts) or "aucun"


def extraction_report(records, queries):
    """Pour chaque requête du jeu de test : critère géographique et période, attendus vs extraits."""
    by_id = {q.id: q for q in queries}
    rows = []
    for r in records:
        q = by_id.get(r["id"])
        if q is None or len(r["turns"]) > 1:
            continue
        req = r["request"]
        geo_expected, geo_extracted = _geo_expected(q), _geo_extracted(req)
        period_expected = f"{q.period[0][:10]} → {q.period[1][:10]}" if q.period else "aucune"
        period_extracted = (f"{req.get('start_date')} → {req.get('end_date')}"
                            if req.get("start_date") or req.get("end_date") else "aucune")
        rows.append({"query_id": q.id, "type": q.type,
                     "lieu attendu": geo_expected, "lieu extrait": geo_extracted,
                     "lieu correct": fold(geo_expected) == fold(geo_extracted),
                     "période attendue": period_expected, "période extraite": period_extracted,
                     "période correcte": period_expected == period_extracted})
    return pd.DataFrame(rows).set_index("query_id")


# --- Le LLM a-t-il gardé les bons événements ? ---

def cited_uids(record):
    """Événements que la réponse présente : son lien, ou à défaut son titre, figure dans le texte."""
    text = record["answer"]
    folded = fold(text)
    return {e["uid"] for e in record["events"]
            if (e.get("url") and e["url"] in text) or (len(fold(e["title"])) > 12 and fold(e["title"]) in folded)}


def answer_events(records, annotations):
    """Une ligne par événement donné au LLM : cité ou écarté dans la réponse, et sa note humaine si elle existe."""
    grades = {(a.query_id, a.uid): a.pertinence for a in annotations.dropna(subset=["pertinence"]).itertuples()}
    rows = []
    for r in records:
        cited = cited_uids(r)
        qid = r["id"].split("-")[0]
        for rank, e in enumerate(r["events"], 1):
            grade = grades.get((qid, e["uid"])) if len(r["turns"]) == 1 else None
            rows.append({"cas": r["id"], "rang": rank, "titre": e["title"], "ville": e["city"],
                         "gardé au tri": e.get("kept"), "raison du tri": e.get("reason"),
                         "cité": e["uid"] in cited, "note humaine": np.nan if grade is None else int(grade)})
    return pd.DataFrame(rows)


# --- RAGAS : fidélité et pertinence de la réponse ---

def evaluated_question(record):
    """Question donnée au juge : la question posée, ou sa reformulation autonome pour une question de suivi."""
    return record["turns"][-1] if len(record["turns"]) == 1 else record["request"]["query"]


def generation_scores(records, judge, show_progress=False):
    rows = []
    for r in records:
        question = evaluated_question(r)
        contexts = [e["context"] for e in r["events"] if e.get("kept", True)]  # ce que le rédacteur a vu
        row = {"cas": r["id"], "type": r["type"], "événements fournis": len(contexts),
               "événements cités": len(cited_uids(r))}
        for metric in ("faithfulness", "answer_relevancy"):
            row[metric] = judge.score(metric, question, r["answer"], contexts)
        rows.append(row)
        if show_progress:
            print(r["id"], {k: row[k] for k in ("faithfulness", "answer_relevancy")}, flush=True)
    return pd.DataFrame(rows).set_index("cas").astype({"faithfulness": float, "answer_relevancy": float})


# --- Contraintes dans les réponses générées ---

def expected_query(case_id, queries, extra=EXTRA_CASES):
    """Contraintes attendues d'un cas : la requête du jeu de test, ou celle dont dérive un cas ajouté."""
    by_id = {q.id: q for q in queries}
    if case_id in by_id:
        return by_id[case_id]
    case = next((c for c in extra if c["id"] == case_id), None)
    if case is None or "based_on" not in case:
        return None
    return dataclasses.replace(by_id[case["based_on"]], id=case_id, **case["constraints"])


def answer_constraint_checks(records, events, queries, annotations, extra=EXTRA_CASES):
    """Une ligne par événement CITÉ dans une réponse : lieu et période (métadonnées), thème (note humaine >= 1).

    Sans période demandée, « période » vérifie que l'événement n'est pas terminé à la date du cas.
    """
    grades = {(a.query_id, a.uid): a.pertinence for a in annotations.dropna(subset=["pertinence"]).itertuples()}
    rows = []
    for r in records:
        query = expected_query(r["id"], queries, extra)
        if query is None:
            continue
        theme_id = query.id.split("-")[0]
        for uid in cited_uids(r):
            checks = check_constraints(events.loc[uid].to_dict(), query)
            if checks["temporelle"] is None:
                end = pd.Timestamp(events.loc[uid, "end"]).tz_convert("Europe/Paris").date()
                checks["temporelle"] = end >= date.fromisoformat(r["today"])
            grade = grades.get((theme_id, uid))
            rows.append({"cas": r["id"], "uid": uid, "titre": events.loc[uid, "title"],
                         "ville": events.loc[uid, "city"], **checks,
                         "thématique": None if grade is None else bool(grade >= 1)})
    return pd.DataFrame(rows)


DAY_NAMES = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MONTH_NAMES = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
               "septembre", "octobre", "novembre", "décembre"]
_DAY = "(" + "|".join(DAY_NAMES) + ")"
WRITTEN_DATE = re.compile(
    rf"\b{_DAY}\s+(\d{{1,2}})(?:er)?(?:\s+(?:et|au|-)\s+{_DAY}\s+(\d{{1,2}})(?:er)?)?\s+"
    rf"({'|'.join(MONTH_NAMES)})(?:\s+(\d{{4}}))?", re.IGNORECASE)
EVENT_PERIOD = re.compile(r"Période exacte : du (\d{2}/\d{2}/\d{4}) au (\d{2}/\d{2}/\d{4})")


def written_dates(text):
    """Dates écrites avec leur jour de la semaine : [(jour écrit, date sans année (jour, mois), année ou None)]."""
    found = []
    for m in WRITTEN_DATE.finditer(text):
        day1, num1, day2, num2, month, year = m.groups()
        month_number = MONTH_NAMES.index(month.lower()) + 1
        year = int(year) if year else None
        found.append((day1.lower(), int(num1), month_number, year))
        if day2:
            found.append((day2.lower(), int(num2), month_number, year))
    return found


def date_errors(record):
    """Dates écrites dans la réponse dont le jour de la semaine est faux.

    L'année est rarement écrite : on retient les années où cette date tombe dans la période d'un des
    événements fournis. La date est juste si, pour l'une d'elles, le jour de la semaine correspond.
    """
    periods = []
    for e in record["events"]:
        match = EVENT_PERIOD.search(e["context"])
        if match:
            periods.append(tuple(pd.to_datetime(d, format="%d/%m/%Y").date() for d in match.groups()))
    errors = []
    for day_name, day, month, year in written_dates(record["answer"]):
        years = [year] if year else sorted({y for start, end in periods for y in range(start.year, end.year + 1)})
        candidates = []
        for y in years:
            try:
                d = date(y, month, day)
            except ValueError:
                continue
            if year or any(start <= d <= end for start, end in periods):
                candidates.append(d)
        if candidates and not any(DAY_NAMES[d.weekday()] == day_name for d in candidates):
            real = ", ".join(f"{DAY_NAMES[d.weekday()]} {d:%d/%m/%Y}" for d in candidates)
            errors.append(f"« {day_name} {day} {MONTH_NAMES[month - 1]} » : c'est un {real}")
    return list(dict.fromkeys(errors))  # une même date peut être écrite deux fois
