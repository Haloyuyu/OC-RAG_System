"""Juge de pertinence automatique : métriques RAGAS évaluées par un LLM Mistral."""

import asyncio
import hashlib
import json
import math
import os
import sys
import types
from datetime import date


def _patch_ragas_imports():
    """RAGAS 0.4.3 importe `ChatVertexAI`, retiré de langchain-community 0.4.

    RAGAS ne s'en sert que dans un test `isinstance` : une classe vide suffit.
    """
    name = "langchain_community.chat_models.vertexai"
    try:
        __import__(name)
    except ImportError:
        module = types.ModuleType(name)
        module.ChatVertexAI = type("ChatVertexAI", (), {})
        sys.modules[name] = module

_patch_ragas_imports()

from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402
from langchain_groq import ChatGroq  # noqa: E402
from langchain_mistralai import ChatMistralAI  # noqa: E402
from ragas import SingleTurnSample  # noqa: E402
from ragas.async_utils import apply_nest_asyncio  # noqa: E402
from ragas.run_config import RunConfig  # noqa: E402
from ragas.llms import LangchainLLMWrapper  # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402
from ragas.metrics import (  # noqa: E402
    ContextRelevance,
    Faithfulness,
    LLMContextPrecisionWithReference,
    ResponseRelevancy,
)

from retrieval_eval import event_card  # noqa: E402

# Juge actuel : Groq, offre gratuite. Un autre modèle que celui du chatbot (gpt-oss-120b) : un juge tend à être
# indulgent avec ses propres réponses, et chaque modèle a son propre quota (8 000 tokens par minute).
# Limite : même famille que le chatbot. qwen3.8-27b, d'une autre famille, est plafonné à 1 000 tokens de sortie
# par minute dans l'offre gratuite : une vérification de fidélité (affirmations + verdicts) dépasse ce plafond.
JUDGE_MODEL = "openai/gpt-oss-20b"
REQUESTS_PER_MINUTE = 20
# Juge des jugements déjà en cache (évaluation de la recherche, réponses v1 et v2), avant que l'API Mistral ne
# devienne payante. Ses scores restent lisibles depuis le cache ; un nouveau jugement échouerait (erreur 402).
MISTRAL_JUDGE_MODEL = "ministral-14b-latest"
MISTRAL_REQUESTS_PER_MINUTE = 2

# context_relevance : pertinence du contexte pour la QUESTION, note 0/1/2 (moyenne de 2 prompts) -> [0, 1]
# context_precision : le contexte est-il utile pour arriver à la RÉPONSE DE RÉFÉRENCE ? -> 0 ou 1
METRICS = {
    "context_relevance": ContextRelevance,
    "context_precision": LLMContextPrecisionWithReference,
}


def judge_llm(model=JUDGE_MODEL, requests_per_minute=None):
    """LLM juge : température 0 (le plus déterministe possible) et débit limité. Un modèle Mistral passe par
    l'API Mistral, les autres par Groq."""
    is_mistral = "mistral" in model
    rpm = requests_per_minute or (MISTRAL_REQUESTS_PER_MINUTE if is_mistral else REQUESTS_PER_MINUTE)
    limiter = InMemoryRateLimiter(requests_per_second=rpm / 60 * 0.95, check_every_n_seconds=0.5, max_bucket_size=1)
    if is_mistral:
        return ChatMistralAI(model=model, temperature=0, max_retries=6, rate_limiter=limiter)
    # gpt-oss raisonne avant de répondre : avec le plafond par défaut (2 048 tokens), la vérification de fidélité
    # s'arrêtait en plein raisonnement, sans réponse (« LLMDidNotFinishException » de RAGAS).
    extra = {"reasoning_effort": "low", "max_tokens": 4096} if model.startswith("openai/gpt-oss") else {}
    return ChatGroq(model=model, temperature=0, max_retries=6, rate_limiter=limiter, **extra)


DAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
          "septembre", "octobre", "novembre", "décembre"]

def dated_question(question, reference_date):
    """Le juge reçoit la date du jour, comme l'annotateur : sinon « ce week-end » n'a pas de sens."""
    d = date.fromisoformat(reference_date)
    return f"(Nous sommes le {DAYS[d.weekday()]} {d.day} {MONTHS[d.month - 1]} {d.year}.) {question}"


class _CachedRagas:
    """Cache JSON sur disque + exécution des coroutines RAGAS dans une boucle asynchrone persistante."""

    def _load_cache(self, cache_path):
        self.cache_path = cache_path
        self.failures = 0
        self._loop = None
        self.cache = {}
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                self.cache = json.load(f)

    def _run(self, coroutine):
        """Exécute dans UNE boucle asynchrone persistante.

        `single_turn_score` de RAGAS crée et ferme une boucle à chaque appel, alors que le
        client HTTP de ChatMistralAI reste lié à la première : « Event loop is closed » dès le 2e.
        """
        try:
            loop = asyncio.get_running_loop()  # Jupyter : la boucle du noyau, persistante
        except RuntimeError:
            loop = None
        if loop is not None:
            apply_nest_asyncio()
            return loop.run_until_complete(coroutine)
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        return self._loop.run_until_complete(coroutine)

    def _save(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, indent=1)


class RagasJudge(_CachedRagas):
    """Score RAGAS de chaque paire (question, événement), mis en cache sur disque.

    La métrique est appelée avec UN seul contexte (la fiche de l'événement) :
    on obtient un score par paire, directement comparable à la note humaine.
    """

    def __init__(self, cache_path, metric="context_relevance", llm=None, model=JUDGE_MODEL):
        self._load_cache(cache_path)
        self.metric_name = metric
        self.model = model
        self.metric = METRICS[metric](llm=LangchainLLMWrapper(llm or judge_llm(model)))

    def key(self, question, context, reference):
        return hashlib.sha256(
            f"{self.metric_name}\n{self.model}\n{question}\n{context}\n{reference}".encode()
        ).hexdigest()

    def judge(self, question, context, reference=None):
        """Score entre 0 et 1, ou None si le LLM n'a pas renvoyé de verdict exploitable."""
        key = self.key(question, context, reference)
        if key not in self.cache:
            sample = SingleTurnSample(user_input=question, retrieved_contexts=[context], reference=reference)
            try:
                score = self._run(self.metric.single_turn_ascore(sample))
            except Exception:  # réponse illisible (JSON invalide...) : on n'arrête pas tout le lot
                score = None
            if score is None or math.isnan(score):
                self.failures += 1
                return None  # pas mis en cache : sera retenté au prochain passage
            self.cache[key] = float(score)
            self._save()  # sauvegarde à chaque verdict : une interruption ne perd rien
        return self.cache[key]

    def judge_pool(self, pool, events, queries, reference_date, show_progress=False):
        """Score pour chaque ligne du pool (query_id, uid)."""
        by_id = {q.id: q for q in queries}
        rows = pool.itertuples()
        if show_progress:
            from tqdm.auto import tqdm
            rows = tqdm(list(rows), desc=f"RAGAS {self.metric_name} ({self.model})", unit="paire")
        scores = []
        for row in rows:
            q = by_id[row.query_id]
            reference = q.expected if self.metric_name == "context_precision" else None
            context = event_card(events.loc[row.uid].to_dict())
            scores.append(self.judge(dated_question(q.question, reference_date), context, reference))
        return scores


# --- Évaluation de la réponse générée (chaîne RAG complète) ---

class AnswerJudge(_CachedRagas):
    """Fidélité et pertinence d'une réponse du chatbot, mises en cache.

    - faithfulness : part des affirmations de la réponse appuyées par les événements fournis
      (le LLM découpe la réponse en affirmations, puis vérifie chacune contre le contexte) ;
    - answer_relevancy : le LLM imagine la question à laquelle la réponse répond, et on mesure sa
      similarité (embeddings) avec la vraie question. Vaut 0 si la réponse est évasive (« je ne sais pas »).

    Réglages imposés par le quota (2 requêtes/min) : RAGAS lance par défaut 3 générations en parallèle pour
    answer_relevancy, avec un délai de 180 s ; la série dépassait le délai, était relancée, et ne finissait jamais.
    """

    STRICTNESS = 1  # questions générées par réponse (3 par défaut dans RAGAS)

    def __init__(self, cache_path, embeddings, llm=None, model=JUDGE_MODEL, cached_only=False):
        """`cached_only` : lit le cache sans jamais appeler le juge (un score absent vaut None)."""
        self._load_cache(cache_path)
        self.model = model
        self.cached_only = cached_only
        if cached_only:
            self.metrics = {}
            return
        wrapped = LangchainLLMWrapper(llm or judge_llm(model), run_config=RunConfig(timeout=600, max_retries=2))
        self.metrics = {
            "faithfulness": Faithfulness(llm=wrapped),
            "answer_relevancy": ResponseRelevancy(llm=wrapped, embeddings=LangchainEmbeddingsWrapper(embeddings),
                                                  strictness=self.STRICTNESS),
        }

    def key(self, metric, question, answer, contexts):
        payload = json.dumps([metric, self.model, question, answer, contexts], ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def score(self, metric, question, answer, contexts):
        """Score entre 0 et 1, ou None (pas de verdict exploitable, ou fidélité sans aucun contexte)."""
        if metric == "faithfulness" and not contexts:
            return None  # réponse « rien trouvé » écrite sans LLM : rien à vérifier
        key = self.key(metric, question, answer, contexts)
        if key not in self.cache and self.cached_only:
            self.failures += 1
            return None
        if key not in self.cache:
            sample = SingleTurnSample(user_input=question, response=answer, retrieved_contexts=list(contexts))
            try:
                value = self._run(self.metrics[metric].single_turn_ascore(sample))
            except Exception:
                value = None
            if value is None or math.isnan(value):
                self.failures += 1
                return None
            self.cache[key] = float(value)
            self._save()
        return self.cache[key]
