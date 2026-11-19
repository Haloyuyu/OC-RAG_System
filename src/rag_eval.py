"""Évaluation de la chaîne RAG complète : réponses en cache, critères extraits, filtrage par le LLM, RAGAS."""

import hashlib
import json
import os
import time
from datetime import date

import numpy as np
import pandas as pd

from chatbot import (
    ANSWER_PROMPT, CHAT_MODEL, DEFAULT_RADIUS_KM, EXTRACTION_PROMPT, EventChatbot, event_context,
)
from open_agenda import OCCITANIE_DEPARTMENTS, fold

# Cas ajoutés aux 15 requêtes du jeu de test
EXTRA_CASES = [
    {"id": "Q01-suivi", "type": "suivi de conversation",
     "turns": ["Je cherche un concert de jazz", "Et à Montpellier ?"],
     "note": "La 2e question n'a de sens qu'avec la 1re : teste la mémoire de la conversation."},
    {"id": "Q02-piège", "type": "piège de titre", "today": "2026-03-01",
     "turns": ["Une dégustation de vins"],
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
    """Empreinte des prompts et du modèle : modifier l'un d'eux invalide les réponses en cache."""
    text = f"{model}\n{prompt_text(EXTRACTION_PROMPT)}\n{prompt_text(ANSWER_PROMPT)}"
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
                    "context": event_context(i, doc)}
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
        contexts = [e["context"] for e in r["events"]]
        row = {"cas": r["id"], "type": r["type"], "événements fournis": len(contexts),
               "événements cités": len(cited_uids(r))}
        for metric in ("faithfulness", "answer_relevancy"):
            row[metric] = judge.score(metric, question, r["answer"], contexts)
        rows.append(row)
        if show_progress:
            print(r["id"], {k: row[k] for k in ("faithfulness", "answer_relevancy")}, flush=True)
    return pd.DataFrame(rows).set_index("cas").astype({"faithfulness": float, "answer_relevancy": float})
