"""Chatbot RAG : la question devient des critères de recherche, FAISS trouve les événements, le LLM répond.

    question ──► extraction des critères (LLM, sortie structurée) ──► filtres de métadonnées
             └─► recherche sémantique filtrée (FAISS) ──► regroupement des doublons
             └─► tri des événements, garder ou écarter avec une raison (LLM, sortie structurée)
             └─► réponse rédigée à partir des seuls événements gardés (LLM)
"""

import argparse
import calendar
import re
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field, field_validator

from open_agenda import OCCITANIE_DEPARTMENTS, fold
from vector_store import search_events

# LLM : Groq, offre gratuite. L'API Mistral est devenue payante (erreur 402 sur tous les appels depuis le
# 26/11/2026). Modèles de chat de l'offre gratuite Groq (vérifié le 26/11/2026) : gpt-oss-120b, gpt-oss-20b,
# qwen3.8-27b ; quota de chacun : 1 000 requêtes par jour et 8 000 tokens par minute. On prend le plus grand.
# Historique (Mistral, 2 requêtes/min) : ministral-3b échouait sur 4 extractions sur 15, ministral-8b inventait
# des périodes, ministral-14b (utilisé pour les versions v1 et v2) était trop sélectif.
CHAT_MODEL = "openai/gpt-oss-120b"
# Sous la limite de requêtes. La limite de tokens (8 000/min, environ 3 appels) est gérée par les réessais du
# client Groq, qui attend le délai indiqué par l'API (en-tête retry-after) après une erreur 429.
REQUESTS_PER_MINUTE = 20

K = 5                    # événements donnés au LLM
CANDIDATES_PER_EVENT = 3  # on en cherche 3 fois plus, pour qu'il en reste K après le regroupement des doublons
DEFAULT_RADIUS_KM = 20
HISTORY_TURNS = 3         # échanges précédents gardés en mémoire (questions de suivi)



def malformed_output(exc):
    """Sortie du LLM inexploitable : JSON invalide, champ hors schéma (la ValidationError de Pydantic est une
    ValueError), ou sortie refusée par Groq parce qu'elle ne respecte pas le schéma (erreur 400).

    Seules ces erreurs ont un repli ; une autre erreur d'API (quota, clé, panne) remonte, au lieu de dégrader la
    recherche en silence (sans filtres).
    """
    return isinstance(exc, (OutputParserException, ValueError)) or getattr(exc, "status_code", None) == 400

DAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
          "septembre", "octobre", "novembre", "décembre"]

Department = Literal[tuple(sorted(OCCITANIE_DEPARTMENTS.values()))]


def french_date(d):
    return f"{DAYS[d.weekday()]} {d.day} {MONTHS[d.month - 1]} {d.year}"


def chat_llm(model=CHAT_MODEL, requests_per_minute=REQUESTS_PER_MINUTE):
    limiter = InMemoryRateLimiter(requests_per_second=requests_per_minute / 60,
                                  check_every_n_seconds=0.2, max_bucket_size=1)
    return ChatGroq(model=model, temperature=0, max_retries=6, rate_limiter=limiter)


def structured(llm, schema):
    """Sortie structurée par schéma JSON : avec Groq, l'appel d'outil (function_calling) a été refusé pour une
    question sur deux lors des essais, le schéma JSON jamais."""
    if isinstance(llm, ChatGroq):
        return llm.with_structured_output(schema, method="json_schema")
    return llm.with_structured_output(schema)


# --- 1. Extraction des critères ---

class SearchRequest(BaseModel):
    """Critères de recherche d'événements extraits de la demande de l'utilisateur."""

    query: str = Field(description=(
        "La demande sous forme de question autonome, avec les mots de l'utilisateur. Si elle prolonge "
        "l'échange précédent (« et à Montpellier ? »), y intégrer ce qui manque (le thème déjà demandé)."))
    city: str | None = Field(None, description="Commune demandée explicitement (« à Toulouse »). Vide sinon.")
    near_city: str | None = Field(None, description=(
        "Commune autour de laquelle chercher, si l'utilisateur dit « près de », « autour de », "
        "« aux environs de ». Vide sinon."))
    radius_km: int | None = Field(None, description=f"Rayon autour de near_city ; {DEFAULT_RADIUS_KM} km par défaut.")
    departments: list[Department] = Field(default_factory=list, description=(
        "Départements demandés : cités directement, ou couverts par la zone géographique nommée "
        "(massif, région naturelle). Vide si aucune zone n'est demandée ou si une commune suffit."))
    start_date: date | None = Field(None, description="Début de la période demandée (date absolue). Vide si aucune période.")
    end_date: date | None = Field(None, description="Fin de la période demandée (date absolue, incluse). Vide si aucune période.")

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def clamp_day(cls, value):
        """« 2026-02-29 » -> 2026-02-28 : une fin de mois mal calculée ne doit pas faire perdre tous les critères."""
        match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", str(value)) if value is not None else None
        if match:
            year, month, day = map(int, match.groups())
            if 1 <= month <= 12:
                return date(year, month, min(max(day, 1), calendar.monthrange(year, month)[1]))
        return value


EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Tu transformes la demande d'un utilisateur en critères de recherche d'événements en Occitanie.\n"
     "Nous sommes le {today} ({today_iso}).\n"
     "- Convertis toute période relative en dates absolues : « ce week-end » = le samedi et le dimanche qui "
     "viennent ; un mois sans année = sa prochaine occurrence ; une saison = ses dates calendaires.\n"
     "- start_date et end_date restent VIDES si la demande ne contient aucune indication de date ou de période.\n"
     "- N'ajoute aucun critère que l'utilisateur n'a pas exprimé, y compris dans l'échange précédent s'il "
     "change de sujet.\n"
     "Exemples :\n"
     "« Un marché de producteurs à Albi » → city = Albi ; aucune date (la demande n'en contient pas).\n"
     "« Des concerts autour de Perpignan en mai » → near_city = Perpignan ; du 1er au 31 mai (prochain mois de mai).\n"
     "« Une balade dans les Cévennes » → departments = Gard, Lozère ; aucune date.\n"
     "« Et pour les enfants ? » après « Un spectacle à Nîmes samedi » → query = « Un spectacle pour enfants à "
     "Nîmes samedi » ; city = Nîmes ; la date de ce samedi."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])


def city_places(store):
    """Commune (forme repliée) -> (nom tel qu'indexé, latitude, longitude) : sert à résoudre « près de X »."""
    rows = [(m.get("city"), m.get("latitude"), m.get("longitude"))
            for m in (doc.metadata for doc in store.docstore._dict.values())]
    df = pd.DataFrame(rows, columns=["city", "lat", "lon"]).dropna()
    df["key"] = df["city"].map(fold)
    centers = df.groupby("key").agg(city=("city", "first"), lat=("lat", "median"), lon=("lon", "median"))
    return {key: (row.city, row.lat, row.lon) for key, row in centers.iterrows()}


def paris_day_start(d):
    return pd.Timestamp(d).tz_localize("Europe/Paris")


def search_filters(request, today, places):
    """Critères -> arguments de `search_events`, et leur description lisible.

    Sans période demandée, on part d'aujourd'hui : un événement terminé n'est pas une réponse utile.
    """
    filters = {"start": paris_day_start(request.start_date or today)}
    period = f"à partir du {(request.start_date or today):%d/%m/%Y}"
    if request.end_date:
        filters["end"] = paris_day_start(request.end_date + timedelta(days=1)) - pd.Timedelta(microseconds=1)
        period = f"du {(request.start_date or today):%d/%m/%Y} au {request.end_date:%d/%m/%Y}"
    criteria = [f"période : {period}"]

    near = places.get(fold(request.near_city)) if request.near_city else None
    if near:
        name, lat, lon = near
        radius = request.radius_km or DEFAULT_RADIUS_KM
        filters["near"] = (lat, lon, radius)
        criteria.append(f"à moins de {radius} km de {name}")
    city = request.city or (request.near_city if request.near_city and not near else None)
    if city:
        name = places.get(fold(city), (city,))[0]  # orthographe de l'index (« Nimes » -> « Nîmes »)
        filters["city"] = name
        criteria.append(f"commune : {name}")
    # toute l'Occitanie cochée (« en Occitanie ») = aucune restriction : l'index ne contient qu'elle
    if request.departments and set(request.departments) != set(OCCITANIE_DEPARTMENTS.values()):
        filters["department"] = list(request.departments)
        criteria.append("départements : " + ", ".join(request.departments))
    return filters, criteria


# --- 2. Recherche ---

def distinct_events(results, k):
    """Un seul résultat par événement récurrent (même titre, même lieu) : le top k reste varié."""
    kept, seen = [], set()
    for doc, score in results:
        meta = doc.metadata
        key = (fold(meta.get("title") or ""), fold(meta.get("location_name") or meta.get("city") or ""))
        if key not in seen:
            seen.add(key)
            kept.append((doc, score))
    return kept[:k]


def event_period(meta):
    """Dates en toutes lettres, avec le jour de la semaine : le LLM n'a pas à le recalculer (erreur de Q05)."""
    start = pd.Timestamp(meta["start"]).tz_convert("Europe/Paris").date()
    end = pd.Timestamp(meta["end"]).tz_convert("Europe/Paris").date()
    return f"le {french_date(start)}" if start == end else f"du {french_date(start)} au {french_date(end)}"


def event_context(number, doc):
    """Ce que le LLM voit d'un événement : le passage trouvé, les dates exactes (avec l'année) et le lien."""
    meta = doc.metadata
    lines = [f"[{number}]", doc.page_content.strip(), f"Période exacte : {event_period(meta)}"]
    if meta.get("conditions") and "Conditions :" not in doc.page_content:
        # les conditions sont dans le dernier passage de la fiche : sans elles, le LLM écrit « aucun tarif indiqué »
        lines.append(f"Conditions : {meta['conditions']}")
    if meta.get("url"):
        lines.append(f"Lien : {meta['url']}")
    return "\n".join(lines)


def requested_period(request):
    """La période demandée en toutes lettres, pour le rédacteur ; vide si l'utilisateur n'en a pas donné."""
    if request.start_date and request.end_date:
        return f"Période demandée : du {french_date(request.start_date)} au {french_date(request.end_date)}.\n\n"
    if request.start_date:
        return f"Période demandée : à partir du {french_date(request.start_date)}.\n\n"
    if request.end_date:
        return f"Période demandée : jusqu'au {french_date(request.end_date)}.\n\n"
    return ""


# --- 3. Tri des événements ---
# Séparé de la rédaction : la v2 triait ET rédigeait en un seul appel, et ministral-14b écartait 18 événements
# jugés pertinents par l'humain, tout en laissant passer le piège du titre. Un tri explicite, événement par
# événement et avec une raison, se contrôle et se mesure directement contre les annotations.

class EventVerdict(BaseModel):
    number: int = Field(description="Numéro de l'événement, indiqué entre crochets dans la liste.")
    keep: bool = Field(description="true si l'événement répond à la demande, false sinon.")
    reason: str = Field(description="La raison, en une courte phrase en français.")


class Triage(BaseModel):
    """Décision pour chaque événement de la liste."""

    verdicts: list[EventVerdict]


TRIAGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Tu tries des événements trouvés par un moteur de recherche, avant de les proposer à un utilisateur.\n"
     "Pour CHAQUE événement numéroté, décide s'il répond à la demande :\n"
     "- keep = true si son thème correspond à ce que cherche l'utilisateur, même s'il propose d'autres "
     "activités en plus (un concert suivi d'un repas reste un concert) ;\n"
     "- keep = false si son thème est différent. Juge sur la description et pas seulement sur le titre : "
     "un spectacle intitulé « Le Marché » n'est pas un marché.\n"
     "Le lieu et les dates ont déjà été vérifiés par le moteur de recherche : ne les prends pas en compte.\n"
     "Si la demande pose une exigence (gratuité, accessibilité, public…) que la fiche ne confirme pas, garde "
     "l'événement : la réponse le signalera.\n"
     "Rédige chaque raison en français."),
    ("human", "Demande : {question}\n\nÉvénements :\n\n{context}"),
])


# --- 4. Rédaction ---

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     # Pas de date du jour ici : ministral-14b la prenait pour la date demandée. La période demandée, elle, est
     # donnée en toutes lettres quand l'utilisateur en a précisé une, et chaque fiche porte ses dates exactes.
     "Tu es l'assistant d'une plateforme de sorties en Occitanie.\n"
     "Tu réponds en français, en vouvoyant l'utilisateur, uniquement à partir des événements fournis.\n"
     "Règles :\n"
     "1. N'invente rien : ni événement, ni date, ni lieu, ni prix, ni lien. Si une information manque, ne la donne pas.\n"
     "2. Présente TOUS les événements fournis : ils ont déjà été choisis pour répondre à la demande.\n"
     "3. Pour chaque événement : titre en gras, date(s) recopiées de la ligne « Période exacte », lieu, une phrase "
     "de description, conditions ou prix s'ils sont indiqués, et le lien.\n"
     "4. Si la question pose une exigence (gratuité, accessibilité, public…) que la fiche ne confirme pas, "
     "signale-le pour l'événement concerné.\n"
     "5. Sois concis : une phrase d'introduction, puis une liste."),
    MessagesPlaceholder("history"),
    ("human", "{question}\n\n{period}Événements sélectionnés :\n\n{context}"),
])


@dataclass
class ChatbotAnswer:
    question: str
    text: str
    request: SearchRequest
    criteria: list[str]
    events: list = field(default_factory=list)    # (Document, score) trouvés par la recherche
    kept: list = field(default_factory=list)      # (Document, score) gardés au tri, donnés au rédacteur
    verdicts: dict = field(default_factory=dict)  # uid -> (gardé ?, raison)


class EventChatbot:
    def __init__(self, store, llm=None, extractor=None, triager=None, today=None, k=K, history_turns=HISTORY_TURNS):
        """`llm` extrait les critères, trie les événements (sorties structurées) et rédige la réponse.

        `extractor` et `triager` le remplacent pour l'extraction et pour le tri (tests).
        """
        self.store = store
        self.llm = llm or chat_llm()
        self.extractor = EXTRACTION_PROMPT | (extractor or structured(self.llm, SearchRequest))
        self.triager = TRIAGE_PROMPT | (triager or structured(self.llm, Triage))
        self.generator = ANSWER_PROMPT | self.llm | StrOutputParser()
        self.today = today or date.today()
        self.k = k
        self.history_turns = history_turns
        self.places = city_places(store)
        self.history = []

    def reset(self):
        self.history = []

    def _recent_history(self):
        return self.history[-2 * self.history_turns:]

    def extract(self, question):
        try:
            return self.extractor.invoke({"question": question, "history": self._recent_history(),
                                          "today": french_date(self.today), "today_iso": self.today.isoformat()})
        except Exception as exc:
            if not malformed_output(exc):
                raise
            return SearchRequest(query=question)  # on cherche avec la question brute, sans filtre de lieu ni de période

    def retrieve(self, request):
        filters, criteria = search_filters(request, self.today, self.places)
        results = search_events(self.store, request.query, k=self.k * CANDIDATES_PER_EVENT, **filters)
        return distinct_events(results, self.k), criteria

    def triage(self, request, events):
        """Événements gardés, et le verdict de chacun. On juge la demande reformulée (autonome), pas la
        question brute : « Et à Montpellier ? » n'a de sens qu'avec l'échange précédent."""
        context = "\n\n".join(event_context(i, doc) for i, (doc, _) in enumerate(events, 1))
        try:
            result = self.triager.invoke({"question": request.query, "context": context})
            by_number = {v.number: v for v in result.verdicts}
        except Exception as exc:
            if not malformed_output(exc):
                raise
            return list(events), {}  # tri illisible : on garde tout, le rédacteur présente les événements trouvés
        kept, verdicts = [], {}
        for i, (doc, score) in enumerate(events, 1):
            verdict = by_number.get(i)
            keep = verdict is None or verdict.keep  # événement oublié par le LLM : gardé
            verdicts[doc.metadata["uid"]] = (keep, verdict.reason if verdict else "pas de verdict : gardé")
            if keep:
                kept.append((doc, score))
        return kept, verdicts

    def ask(self, question):
        request = self.extract(question)
        events, criteria = self.retrieve(request)
        kept, verdicts = self.triage(request, events) if events else ([], {})
        if kept:
            context = "\n\n".join(event_context(i, doc) for i, (doc, _) in enumerate(kept, 1))
            text = self.generator.invoke({"question": question, "history": self._recent_history(),
                                          "period": requested_period(request), "context": context})
        elif events:  # tout écarté au tri : message fixe, plutôt que de laisser le LLM improviser
            text = (f"Parmi les événements trouvés ({' ; '.join(criteria)}), aucun ne correspond à votre demande. "
                    "Essayez de la formuler autrement, ou d'élargir la période ou la zone de recherche.")
        else:  # rien ne passe les filtres : inutile d'appeler le LLM
            text = (f"Je n'ai trouvé aucun événement correspondant ({' ; '.join(criteria)}). "
                    "Essayez d'élargir la période ou la zone de recherche.")
        self.history += [HumanMessage(question), AIMessage(text)]
        return ChatbotAnswer(question, text, request, criteria, events, kept, verdicts)


# --- Interface en ligne de commande ---

def main():
    from dotenv import load_dotenv

    from local_embeddings import local_embeddings
    from vector_store import load_vector_store

    parser = argparse.ArgumentParser(description="Chatbot des événements en Occitanie")
    parser.add_argument("--index", default="data/faiss_index_e5")
    parser.add_argument("--cache", default="data/embeddings_e5.sqlite")
    parser.add_argument("--date", default="2026-03-13",
                        help="date du jour simulée : l'index est un instantané (oct. 2025 - oct. 2026)")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv()
    store = load_vector_store(args.index, local_embeddings(args.cache))
    bot = EventChatbot(store, today=date.fromisoformat(args.date))
    print(f"{store.index.ntotal} passages indexés — nous sommes le {french_date(bot.today)}.")
    print("Posez votre question (« /nouveau » pour changer de sujet, « /quitter » pour sortir).\n")

    while True:
        try:
            question = input("Vous > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question in {"/quitter", "/q"}:
            break
        if question == "/nouveau":
            bot.reset()
            continue
        if not question:
            continue
        answer = bot.ask(question)
        print(f"\n[critères : {' ; '.join(answer.criteria)}]\n")
        print(f"Assistant > {answer.text}\n")


if __name__ == "__main__":
    main()
