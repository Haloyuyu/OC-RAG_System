"""Tests du chatbot RAG, sans appel à l'API : LLM, extracteur et trieur sont remplacés par des fonctions factices."""

from datetime import date

import pandas as pd
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda

from chatbot import (
    DEFAULT_RADIUS_KM,
    EventChatbot,
    EventVerdict,
    SearchRequest,
    Triage,
    city_places,
    distinct_events,
    event_context,
    french_date,
    requested_period,
    search_filters,
)
from open_agenda import OCCITANIE_DEPARTMENTS
from vector_store import build_vector_store

TODAY = date(2026, 3, 1)  # l'échantillon : 3 événements le 14 mars 2026, le « Grand festival » de Nîmes en décembre 2025


@pytest.fixture
def store(dataset):
    _, chunks = dataset
    return build_vector_store(chunks, DeterministicFakeEmbedding(size=64), kind="flat")


@pytest.fixture
def places(store):
    return city_places(store)


def fixed_extractor(**criteria):
    """Remplace l'extraction par le LLM : renvoie toujours les mêmes critères."""
    return RunnableLambda(lambda prompt: SearchRequest(**criteria))


class FakeLLM:
    """LLM de génération factice : enregistre les prompts reçus et répond un texte fixe."""

    def __init__(self, reply="Voici ma réponse."):
        self.prompts = []
        self.reply = reply

    def runnable(self):
        return RunnableLambda(lambda prompt: self.prompts.append(prompt.to_string()) or self.reply)


def fixed_triage(*rejected):
    """Remplace le tri par le LLM : écarte les événements dont le numéro est donné, garde les autres."""
    return RunnableLambda(lambda prompt: Triage(verdicts=[
        EventVerdict(number=n, keep=False, reason="hors sujet") for n in rejected]))


def make_bot(store, extractor, llm=None, triager=None, **kwargs):
    llm = llm or FakeLLM()
    return EventChatbot(store, llm=llm.runnable(), extractor=extractor, triager=triager or fixed_triage(),
                        today=TODAY, **kwargs), llm


def test_french_date():
    assert french_date(date(2026, 3, 13)) == "vendredi 13 mars 2026"


def test_city_places(places):
    name, lat, lon = places["nimes"]
    assert name == "Nîmes"
    assert (lat, lon) == pytest.approx((43.59, 1.45))


class TestSearchFilters:
    def test_without_period_past_events_are_excluded(self, places):
        filters, criteria = search_filters(SearchRequest(query="jazz"), TODAY, places)
        assert filters == {"start": pd.Timestamp("2026-03-01", tz="Europe/Paris")}
        assert criteria == ["période : à partir du 01/03/2026"]

    def test_period_end_day_is_included(self, places):
        request = SearchRequest(query="jazz", start_date=date(2026, 3, 14), end_date=date(2026, 3, 15))
        filters, criteria = search_filters(request, TODAY, places)
        assert filters["start"] == pd.Timestamp("2026-03-14", tz="Europe/Paris")
        assert filters["end"] == pd.Timestamp("2026-03-15 23:59:59.999999", tz="Europe/Paris")
        assert criteria == ["période : du 14/03/2026 au 15/03/2026"]

    def test_requested_past_period_is_kept(self, places):
        request = SearchRequest(query="festival", start_date=date(2025, 12, 1), end_date=date(2025, 12, 31))
        filters, _ = search_filters(request, TODAY, places)
        assert filters["start"] == pd.Timestamp("2025-12-01", tz="Europe/Paris")

    def test_city_takes_the_spelling_of_the_index(self, places):
        filters, criteria = search_filters(SearchRequest(query="x", city="NIMES"), TODAY, places)
        assert filters["city"] == "Nîmes"
        assert "commune : Nîmes" in criteria

    def test_near_known_city(self, places):
        filters, criteria = search_filters(SearchRequest(query="x", near_city="Toulouse"), TODAY, places)
        lat, lon, radius = filters["near"]
        assert (lat, lon) == pytest.approx((43.59, 1.45))
        assert radius == DEFAULT_RADIUS_KM
        assert "city" not in filters
        assert f"à moins de {DEFAULT_RADIUS_KM} km de Toulouse" in criteria

    def test_near_unknown_city_falls_back_to_city(self, places):
        filters, _ = search_filters(SearchRequest(query="x", near_city="Rodez", radius_km=10), TODAY, places)
        assert "near" not in filters
        assert filters["city"] == "Rodez"

    def test_departments(self, places):
        filters, criteria = search_filters(SearchRequest(query="x", departments=["Gard", "Hérault"]), TODAY, places)
        assert filters["department"] == ["Gard", "Hérault"]
        assert "départements : Gard, Hérault" in criteria

    def test_all_occitanie_means_no_department_filter(self, places):
        request = SearchRequest(query="x", departments=list(OCCITANIE_DEPARTMENTS.values()))
        filters, criteria = search_filters(request, TODAY, places)
        assert "department" not in filters
        assert len(criteria) == 1

    @pytest.mark.parametrize("raw, expected", [
        ("2026-02-29", date(2026, 2, 28)),   # 2026 n'est pas bissextile
        ("2026-04-31", date(2026, 4, 30)),
        ("2028-02-29", date(2028, 2, 29)),   # 2028 l'est
        (date(2026, 3, 14), date(2026, 3, 14)),
    ])
    def test_impossible_day_is_clamped_to_month_end(self, raw, expected):
        assert SearchRequest(query="x", end_date=raw).end_date == expected

    def test_unknown_department_is_rejected(self):
        with pytest.raises(ValueError):
            SearchRequest(query="x", departments=["Bouches-du-Rhône"])


def doc(title, place, uid):
    return Document(page_content=title, metadata={"uid": uid, "title": title, "location_name": place})


def test_distinct_events_groups_recurring_events():
    results = [(doc("Concert jazz", "Le Noctambus", "1"), 0.9),
               (doc("CONCERT JAZZ", "Le Noctambus", "2"), 0.8),   # même événement, autre date
               (doc("Concert jazz", "Salle des fêtes", "3"), 0.7),  # même titre, autre lieu : gardé
               (doc("Atelier", "Médiathèque", "4"), 0.6)]
    kept = distinct_events(results, k=2)
    assert [d.metadata["uid"] for d, _ in kept] == ["1", "3"]


def test_event_context(store):
    document = next(d for d in store.docstore._dict.values() if d.metadata["uid"] == "1")
    context = event_context(3, document)
    assert context.startswith("[3]\n")
    assert document.page_content.strip() in context
    assert "Période exacte : le samedi 14 mars 2026" in context  # jour de la semaine écrit, pas à recalculer
    assert "Lien : https://openagenda.com/e/1" in context


def test_event_context_adds_conditions_missing_from_the_passage(store):
    """Les conditions sont dans le dernier passage d'une fiche : les autres passages ne les ont pas."""
    document = next(d for d in store.docstore._dict.values() if d.metadata["uid"] == "1")
    metadata = {**document.metadata, "conditions": "Tarifs : 280€"}
    head = Document("Titre : Concert de jazz\nRésumé : un concert.", metadata=metadata)
    assert "Conditions : Tarifs : 280€" in event_context(1, head)
    tail = Document("Titre : Concert de jazz\nConditions : Tarifs : 280€", metadata=metadata)
    assert event_context(1, tail).count("Conditions :") == 1  # déjà dans le passage : pas répétées


class TestAsk:
    def test_answer_from_retrieved_events(self, store):
        bot, llm = make_bot(store, fixed_extractor(query="concert de jazz", city="Toulouse"))
        answer = bot.ask("Un concert de jazz à Toulouse ?")
        assert answer.text == "Voici ma réponse."
        uids = [d.metadata["uid"] for d, _ in answer.events]
        assert "1" in uids and "7" not in uids  # Nîmes, et passé
        prompt = llm.prompts[0]
        assert "Nous sommes le" not in prompt  # la période est garantie par les filtres
        assert "[1]" in prompt and "Lien : https://openagenda.com/e/1" in prompt
        assert "commune : Toulouse" not in prompt  # critères appliqués par les filtres, pas répétés au LLM
        assert answer.criteria == ["période : à partir du 01/03/2026", "commune : Toulouse"]

    def test_requested_past_period(self, store):
        extractor = fixed_extractor(query="festival", start_date=date(2025, 12, 1), end_date=date(2025, 12, 31))
        bot, _ = make_bot(store, extractor)
        assert [d.metadata["uid"] for d, _ in bot.ask("Un festival en décembre 2025").events] == ["7"]

    def test_no_event_no_llm_call(self, store):
        bot, llm = make_bot(store, fixed_extractor(query="ski nautique", departments=["Lozère"]))
        answer = bot.ask("Du ski nautique en Lozère")
        assert answer.events == []
        assert llm.prompts == []
        assert answer.text.startswith("Je n'ai trouvé aucun événement correspondant (période : à partir du 01/03/2026 ; départements : Lozère)")

    def test_triage_decides_what_the_generator_sees(self, store):
        bot, llm = make_bot(store, fixed_extractor(query="jazz"), triager=fixed_triage(1))
        answer = bot.ask("Un concert de jazz")
        rejected = answer.events[0][0].metadata["uid"]
        assert [d.metadata["uid"] for d, _ in answer.kept] == [d.metadata["uid"] for d, _ in answer.events[1:]]
        assert answer.verdicts[rejected] == (False, "hors sujet")
        assert answer.events[0][0].metadata["title"] not in llm.prompts[0].split("Événements sélectionnés")[1]

    def test_everything_rejected_gives_fixed_answer_without_generation(self, store):
        bot, llm = make_bot(store, fixed_extractor(query="jazz"), triager=fixed_triage(1, 2, 3, 4, 5))
        answer = bot.ask("Un concert de jazz")
        assert answer.events and answer.kept == []
        assert llm.prompts == []
        assert answer.text.startswith("Parmi les événements trouvés (période : à partir du 01/03/2026), aucun ne correspond")

    def test_triage_failure_keeps_everything(self, store):
        def broken(prompt):
            raise ValueError("sortie JSON invalide")
        bot, _ = make_bot(store, fixed_extractor(query="jazz"), triager=RunnableLambda(broken))
        answer = bot.ask("Un concert de jazz")
        assert answer.kept == answer.events and answer.verdicts == {}

    def test_triage_judges_the_standalone_request(self, store):
        seen = []
        triager = RunnableLambda(lambda prompt: seen.append(prompt.to_string()) or Triage(verdicts=[]))
        bot, _ = make_bot(store, fixed_extractor(query="concert de jazz à Toulouse"), triager=triager)
        bot.ask("Et à Toulouse ?")
        assert "Demande : concert de jazz à Toulouse" in seen[0]

    def test_requested_period_is_given_in_words(self, store):
        extractor = fixed_extractor(query="jazz", start_date=date(2026, 3, 14), end_date=date(2026, 3, 15))
        bot, llm = make_bot(store, extractor)
        bot.ask("Du jazz ce week-end ?")
        assert "Période demandée : du samedi 14 mars 2026 au dimanche 15 mars 2026." in llm.prompts[0]

    def test_extraction_failure_falls_back_to_raw_question(self, store):
        def broken(prompt):
            raise ValueError("sortie JSON invalide")
        bot, _ = make_bot(store, RunnableLambda(broken))
        answer = bot.ask("Un concert de jazz")
        assert answer.request == SearchRequest(query="Un concert de jazz")
        assert answer.events

    def test_history_reaches_extractor_and_generator(self, store):
        seen = []
        extractor = RunnableLambda(lambda prompt: seen.append(prompt.to_string()) or SearchRequest(query="jazz"))
        bot, llm = make_bot(store, extractor)
        bot.ask("Un concert de jazz")
        bot.ask("Et à Montpellier ?")
        assert "Un concert de jazz" in seen[1] and "Voici ma réponse." in seen[1]
        assert "Un concert de jazz" in llm.prompts[1]
        assert len(bot.history) == 4

    def test_history_is_limited_and_reset(self, store):
        seen = []
        extractor = RunnableLambda(lambda prompt: seen.append(prompt.to_messages()) or SearchRequest(query="jazz"))
        bot, _ = make_bot(store, extractor, history_turns=1)
        for question in ["Q1", "Q2", "Q3"]:
            bot.ask(question)
        assert len(seen[-1]) == 2 + 2  # système + 1 échange gardé + question
        bot.reset()
        bot.ask("Q4")
        assert len(seen[-1]) == 2


@pytest.mark.parametrize("start, end, expected", [
    (date(2026, 3, 14), date(2026, 3, 15), "Période demandée : du samedi 14 mars 2026 au dimanche 15 mars 2026.\n\n"),
    (date(2026, 6, 1), None, "Période demandée : à partir du lundi 1 juin 2026.\n\n"),
    (None, None, ""),
])
def test_requested_period(start, end, expected):
    assert requested_period(SearchRequest(query="x", start_date=start, end_date=end)) == expected


def test_api_errors_are_not_hidden_by_the_fallbacks(store):
    """Un quota dépassé ne doit pas se transformer en recherche sans filtres."""
    class QuotaError(Exception):
        pass

    def quota(prompt):
        raise QuotaError("429")

    bot, _ = make_bot(store, RunnableLambda(quota))
    with pytest.raises(QuotaError):
        bot.ask("Un concert de jazz")
    bot, _ = make_bot(store, fixed_extractor(query="jazz"), triager=RunnableLambda(quota))
    with pytest.raises(QuotaError):
        bot.ask("Un concert de jazz")


@pytest.mark.parametrize("status, falls_back", [(400, True), (429, False), (402, False)])
def test_groq_schema_refusal_falls_back_but_other_api_errors_propagate(store, status, falls_back):
    """Groq renvoie 400 quand la sortie ne respecte pas le schéma JSON : c'est une sortie mal formée."""
    class ApiError(Exception):
        status_code = status

    def failing(prompt):
        raise ApiError(f"Error code: {status}")

    bot, _ = make_bot(store, RunnableLambda(failing))
    if falls_back:
        assert bot.ask("Un concert de jazz").request == SearchRequest(query="Un concert de jazz")
    else:
        with pytest.raises(ApiError):
            bot.ask("Un concert de jazz")
