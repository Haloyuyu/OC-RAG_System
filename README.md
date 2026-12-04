# **PROJET 9** - Concevoir et Déployer un système RAG

> Assistant intelligent de recommandation d'événements culturels

## 0 Setup du projet
```bash
poetry install
poetry env use python
```

Créer un fichier `.env` à la racine avec la clé de l'offre gratuite de Groq :

```bash
GROQ_API_KEY=...
```

Les embeddings sont calculés en local : le modèle `intfloat/multilingual-e5-base` (1,1 Go) est téléchargé au premier lancement. Les données (`data/`) ne sont pas versionnées : elles se reconstruisent avec `notebooks/open-agenda.ipynb` (collecte, nettoyage, découpage), puis `python src/build_local_index.py` (vectorisation e5 et index FAISS, environ 2 heures sur processeur).

## 1 Objectifs du projet

**Contexte**

Puls-Events, plateforme de sorties culturelles, veut montrer à ses équipes produit et marketing qu'elle peut intégrer un chatbot capable de **répondre aux questions des utilisateurs** (« Que faire à Toulouse ce week-end ? ») à partir des **événements publiés sur OpenAgenda**.

**Problématique**

Un LLM seul ne connaît pas les événements à venir, et invente quand il ne sait pas. Un moteur de recherche seul renvoie une liste, sans comprendre « ce week-end » ni « près de Montpellier ». Un système **RAG** combine les deux : il retrouve les événements pertinents dans une base vectorielle, puis demande au LLM de rédiger une réponse **uniquement à partir de ces événements**, avec leurs liens. Les réponses restent à jour (il suffit de réindexer) et vérifiables.

**Objectif du POC**

- **Faisabilité technique** : une chaîne complète, de la collecte des données à une API REST.
- **Valeur métier** : des réponses justes sur le lieu, la date et le thème, avec un lien vers chaque événement.
- **Performance mesurée** : qualité de la recherche (annotations humaines), fidélité et pertinence des réponses (RAGAS), respect des contraintes, temps de réponse.

**Périmètre**

| Élément             | Valeur |
| ------------------- | ------ |
| Zone géographique   | Occitanie (13 départements) |
| Période d'événements | Événements qui chevauchent octobre 2025 - octobre 2026 ; date du jour simulée au vendredi 13 mars 2026 |
| Données utilisées   | 29 493 événements publics OpenAgenda (après nettoyage), découpés en 41 466 passages |

## 2 Architecture du système

**Schéma global**

```mermaid
flowchart LR
    A[OpenAgenda via Opendatasoft] --> B[Nettoyage]
    B --> C[Chunking]
    C --> D[Embeddings multilingual-e5-base, en local]
    D --> E[(Index FAISS HNSW)]
    F[Utilisateur] --> G[API REST FastAPI]
    G --> H[Chaîne LangChain]
    H -->|1. extraction des critères| I[LLM gpt-oss-120b via Groq]
    H -->|2. recherche filtrée| E
    H -->|3. tri des événements| I
    H -->|4. rédaction| I
    H --> G
```

**La chaîne, pour une question** (`src/chatbot.py`) :
1. **Extraction des critères** : le LLM traduit la question en filtres (commune, rayon autour d'une commune, départements, période) et en requête de recherche, en sortie structurée.
2. **Recherche filtrée** : FAISS renvoie 15 passages qui respectent les filtres ; les doublons (événements récurrents) sont regroupés pour garder 5 événements distincts.
3. **Tri** : le LLM garde ou écarte chaque événement, avec une raison.
4. **Rédaction** : le LLM présente les événements gardés (dates en toutes lettres, lieu, conditions, lien). Si aucun n'est gardé, un message fixe le dit, sans LLM.

La conversation garde les 3 derniers échanges : « Et à Montpellier ? » reprend la question précédente.

**Technologies utilisées**

| Composant           | Technologie              | Rôle |
| ------------------- | ------------------------ | ---- |
| Langage             | Python 3.12              | Tout le projet |
| Gestion des dépendances | Poetry               | Environnement reproductible (`pyproject.toml`, `poetry.lock`) |
| Source de données   | API Opendatasoft (miroir OpenAgenda, sans clé) | Collecte des événements |
| Embeddings          | `intfloat/multilingual-e5-base` (sentence-transformers, en local) | Vectorisation des passages et des questions (768 dimensions) |
| Base vectorielle    | Faiss (`faiss-cpu`), index HNSW | Recherche des passages proches de la question |
| Orchestration LLM   | LangChain                | Prompts, sorties structurées, vector store, mémoire de conversation |
| LLM                 | `openai/gpt-oss-120b` via Groq (offre gratuite) | Extraction des critères, tri, rédaction |
| Évaluation          | RAGAS, juge `openai/gpt-oss-20b` via Groq | Fidélité et pertinence des réponses |
| API                 | FastAPI + uvicorn        | Endpoint `/ask` |
| Tests               | pytest                   | 277 tests hors ligne (LLM et embeddings factices) |

**Historique des modèles.** Jusqu'au 26/11/2026, le projet utilisait Mistral (`mistral-embed` pour les embeddings, `ministral-14b` pour le LLM). L'API Mistral refuse depuis tous les appels sans abonnement (erreur 402). Le projet reste sur des services gratuits : embeddings calculés en local, LLM via l'offre gratuite de Groq. Les résultats obtenus avec Mistral (évaluation de la recherche, chaîne v1 et v2) sont conservés dans `evaluation/`.

## 3 Préparation et vectorisation des données

**Source de données**

API Opendatasoft, jeu `evenements-publics-openagenda` (`src/open_agenda.py`, notebook `open-agenda.ipynb`) :
- filtre `location_region = Occitanie` ;
- événements qui **chevauchent** la fenêtre du 01/10/2025 au 29/10/2026 (une exposition commencée avant reste proposable) ;
- endpoint `/exports/json` (et non `/records`, plafonné à 10 000 résultats) : **30 095 événements bruts**, 26 colonnes.

**Nettoyage**

Un audit compte chaque type d'anomalie avant et après nettoyage.
- **Normalisations** (l'événement est gardé) : HTML, entités et Markdown retirés des textes ; codes postaux sur 5 chiffres (`9230` → `09230`) ; département déduit du code postal ou reconnu par son nom (`Erau` → Hérault, `HAUTE GARONNE`) ; coordonnées hors Occitanie vidées ; âges « sans limite » (99, 121) vidés ; dates converties en UTC.
- **Suppressions** : 602 événements retirés, dont 459 doublons publiés sur plusieurs agendas, 84 annulés ou reportés, 39 sans titre en français, 14 dont le titre annonce une annulation et 6 hors Occitanie. Il reste **29 493 événements**.

**Chunking**

- **Pourquoi** : un vecteur résume tout un texte ; une description longue et variée donne un vecteur flou, et des passages courts coûtent moins de tokens au LLM.
- **Comment** (`src/chunking.py`) : chaque passage commence par un **en-tête répété** (titre, dates, lieu), suivi d'un morceau du corps (résumé, description, mots-clés, organisateur, conditions, âge, accessibilité…). `RecursiveCharacterTextSplitter` coupe d'abord entre les champs, puis entre les phrases.
- **Taille : 1 000 caractères de corps, 150 de chevauchement.** Le corps médian fait environ 800 caractères : 83 % des événements tiennent en un seul passage, seules les descriptions longues sont découpées. À 500 caractères, 80 % des événements seraient coupés ; à 1 500, les descriptions riches redeviendraient un seul vecteur flou. Résultat : **41 466 passages**.

**Embedding**

- Modèle utilisé : `intfloat/multilingual-e5-base`, en local sur processeur (`src/local_embeddings.py`). Préfixes imposés par le modèle : « passage: » pour les passages, « query: » pour les questions. Avant la coupure de l'API Mistral : `mistral-embed` (1 024 dimensions).
- Dimensionnalité : 768.
- Logique de batch : lots de 32 passages ; chaque vecteur est enregistré dans un **cache SQLite** dès son calcul, sous la clé `sha256(modèle + texte)` : une interruption ne perd rien, et un changement de modèle ne mélange pas les vecteurs. Vectorisation complète : 2 heures sur un processeur 6 cœurs.
- Format des vecteurs : `float32`, normalisés (norme 1) : le produit scalaire est la similarité cosinus.

## 4 Choix du modèle NLP

**Modèle sélectionné**

`openai/gpt-oss-120b`, via l'offre gratuite de Groq, à température 0, pour les trois appels de la chaîne (extraction, tri, rédaction).

**Pourquoi ce modèle ?**

- **Coût** : gratuit : 1 000 requêtes par jour, 8 000 tokens par minute, et un plafond de tokens par jour (200 000 mesurés pour `gpt-oss-20b`, le juge). Avec le même plafond, environ 30 questions par jour, à 6 000 tokens chacune. Le projet n'utilise aucun service payant.
- **Qualité** : le plus grand modèle de l'offre gratuite de Groq. Mesuré sur le jeu de test : 93 % de lieux et de périodes extraits correctement (87 % avec `ministral-14b`), aucune date fausse dans les réponses.
- **Vitesse** : 6 à 11 secondes par question dans l'API, 33 secondes en moyenne pendant l'évaluation (limiteur de débit), contre 73 secondes avec `ministral-14b`.
- **Compatibilité LangChain** : `langchain-groq` (`ChatGroq`), sorties structurées en mode `json_schema`.

**Prompting**

Trois prompts, dans `src/chatbot.py` (voir [Annexes](#10-annexes)) :
- **extraction** : la date du jour, la conversion des périodes relatives en dates (« ce week-end », « en mai », « cet été »), quatre exemples (une commune, un rayon, une zone, une question de suivi), et deux consignes : laisser la période vide si la question n'en contient pas, n'ajouter aucun critère que l'utilisateur n'a pas exprimé ;
- **tri** : juger le thème sur la description et pas sur le titre (« un spectacle intitulé Le Marché n'est pas un marché ») ; garder un événement dont une exigence (gratuité, accessibilité) n'est pas confirmée, pour que la réponse le signale ;
- **rédaction** : n'utiliser que les événements fournis, les présenter tous, recopier les dates de la ligne « Période exacte », signaler une exigence non confirmée.

**Limites du modèle**

- **Non déterministe** malgré la température 0 : un même événement peut être gardé lors d'un essai, écarté lors d'un autre.
- **Tri trop permissif sur une exigence contredite** : un jardin payant gardé pour une activité « gratuite » (la réponse le signale).
- **Quotas gratuits** : au-delà d'une question par minute, le client attend ; la notation RAGAS des 34 réponses a dû s'étaler sur plusieurs jours (quota journalier du juge).

## 5 Construction de la base vectorielle

**Index Faiss utilisé**

`IndexHNSWFlat` en produit scalaire (`M = 32`, `efConstruction = 200`, `efSearch = 128`), choisi après comparaison sur les 41 466 vecteurs :

| | Flat (exact) | HNSW | IVF |
|---|---|---|---|
| Latence par requête | ~10,6 ms | **~0,4 ms** | ~0,4 ms |
| Rappel@10 | 100 % | **99,96 %** | 95,8 % |
| Mémoire | 170 Mo | 181 Mo | 174 Mo |

HNSW est aussi rapide qu'IVF sans en perdre la précision, et n'a pas besoin d'entraînement : on peut ajouter des événements sans reconstruire l'index.

**Stratégie de persistance**

- Format de sauvegarde : format LangChain FAISS (`save_local`) : `index.faiss` (vecteurs et graphe HNSW) et `index.pkl` (docstore : texte et métadonnées de chaque passage, table position → identifiant).
- Nommage : `data/faiss_index_e5/` (index actuel), `data/faiss_index/` (index `mistral-embed` d'origine) ; caches de vecteurs `data/embeddings_e5.sqlite` et `data/embeddings_cache.sqlite`. Identifiant de passage : `{uid de l'événement}-{numéro du passage}`.
- Vérifications après construction : autant de vecteurs que de passages, aucun passage absent, chaque événement indexé, vecteurs de norme 1, 500 passages tirés au hasard retrouvés par leur propre vecteur. L'index e5 est vérifié identique à l'index d'origine, passage par passage (texte et métadonnées).

**Métadonnées associées**

| Groupe | Champs | Usage |
|---|---|---|
| Identifiants | `chunk_id`, `chunk_index`, `chunk_count`, `uid` | Relier un passage à son événement, regrouper les passages d'un même événement |
| Dates | `start`, `end` (ISO 8601 UTC), `daterange` (texte) | Filtre de période, dates en toutes lettres dans la réponse |
| Lieu | `location_name`, `address`, `city`, `postalcode`, `department`, `latitude`, `longitude` | Filtres par commune, département et rayon |
| Contenu | `title`, `description`, `keywords`, `conditions`, `age_min`, `age_max`, `attendance_mode`, `status` | Affichage ; les conditions sont ajoutées à la fiche donnée au LLM quand le passage trouvé ne les contient pas |
| Liens | `registration`, `url` | Lien vers l'événement dans la réponse |

## 6 API et endpoints exposés

**Framework utilisé** : FastAPI (`src/api.py`), servi par uvicorn.

**Lancement**

```bash
uvicorn api:app --app-dir src        # depuis la racine du projet
```

L'index FAISS et le modèle d'embeddings sont chargés au démarrage (environ 15 secondes). La documentation interactive (Swagger) est sur http://127.0.0.1:8000/docs.

**Endpoints clés**

| Méthode  | Endpoint                 | Description                                                          |
| -------- | ------------------------ | -------------------------------------------------------------------- |
| `POST`   | `/ask`                   | Question utilisateur, réponse du système et événements trouvés       |
| `GET`    | `/health`                | État du service : modèle, nombre de passages indexés, conversations  |
| `DELETE` | `/sessions/{session_id}` | Termine une conversation (oublie son historique)                     |

**Format des requêtes / réponses**

```jsonc
// Requête /ask
{
  "question": "Que faire à Toulouse ce week-end ?",
  "session_id": null,         // facultatif : reprend une conversation (questions de suivi)
  "today": "2026-03-13"       // facultatif : date simulée, l'index est un instantané
}

// Réponse /ask (extrait)
{
  "session_id": "3f2a…",      // à renvoyer pour poser une question de suivi
  "question": "Que faire à Toulouse ce week-end ?",
  "answer": "Voici quelques suggestions d'activités à Toulouse pour le week-end du 14-15 mars 2026 : …",
  "criteria": ["période : du 14/03/2026 au 15/03/2026", "commune : Toulouse"],
  "events": [
    {
      "uid": "6157251", "title": "Parcours humour et fantaisie",
      "dates": "du dimanche 21 décembre 2025 au dimanche 19 avril 2026",
      "city": "Toulouse", "location": "Musée des Augustins", "url": "https://openagenda.com/…",
      "score": 0.838, "kept": true,
      "reason": "Parcours humoristique au Musée des Augustins, visite ludique adaptée au week-end."  // rédigée par le LLM au tri
    }
  ],
  "seconds": 52.0
}
```

**Exemple d'appel API**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Un concert de jazz"}'
```

Sous Windows, envoyer le corps en UTF-8 (fichier `-d @question.json`) ou utiliser le script de démonstration, qui enchaîne une question et une question de suivi : `python src/demo_api.py`.

**Démonstration** : « Je cherche un concert de jazz » renvoie 4 concerts de jazz en 11 secondes (une jam session écartée au tri) ; « Et à Montpellier ? », dans la même conversation, est compris comme « concert de jazz à Montpellier » et répond en 6 secondes qu'aucun des 5 concerts trouvés à Montpellier n'est du jazz, avec la raison de chaque rejet.

**Tests effectués et documentés**

`tests/test_api.py` (15 tests, sans appel au LLM : vrai chatbot et vrai index d'échantillon, LLM factice) : réponse et événements gardés ou écartés au tri, date par défaut, conversation de suivi, conversation inconnue ou terminée, oubli des plus anciennes conversations, requêtes invalides (422), erreurs du service LLM.

**Gestion des erreurs / limitations**

| Situation | Réponse |
| --------- | ------- |
| Requête invalide (question vide ou de plus de 500 caractères, date mal formée) | `422` |
| `session_id` inconnu ou expiré (100 conversations gardées en mémoire au plus) | `404` |
| Quota du LLM atteint (Groq, offre gratuite) | `503`, en-tête `Retry-After: 60` |
| Clé d'API refusée | `503`, message explicite |
| Autre erreur | `500` |

- **Quotas gratuits de Groq** (`openai/gpt-oss-120b`) : 1 000 requêtes par jour, 8 000 tokens par minute, et un plafond de tokens par jour (200 000 mesurés pour `gpt-oss-20b`). Chaque question fait 3 appels au LLM (extraction des critères, tri, rédaction), soit environ 6 000 tokens : au-delà d'une question par minute, le client attend le délai indiqué par Groq. Toutes les conversations partagent le même limiteur de débit.
- **Embeddings calculés en local** (`intfloat/multilingual-e5-base`) : gratuits et sans limite ; le modèle est chargé depuis le disque au démarrage, sans appel réseau une fois téléchargé.
- **Les conversations sont gardées en mémoire** : elles sont perdues au redémarrage, et ne sont pas partagées entre plusieurs processus.

## 7 Évaluation du système

L'évaluation se fait en deux temps : la **recherche** seule (`notebooks/evaluation.ipynb`), puis la **chaîne complète** (`notebooks/rag.ipynb`).

**Jeu de test annoté**

- Nombre d'exemples : **15 requêtes** (`evaluation/queries.yaml`) couvrant 7 types de questions (thématique, géographique, temporelle, combinée, pratique, formulation libre, sans réponse), avec leurs contraintes attendues ; plus 2 cas pour la chaîne complète (une question de suivi, un piège de titre).
- Méthode d'annotation : **144 paires (requête, événement) notées à l'aveugle** sur 0/1/2 (hors sujet, partiel, pertinent) par un humain, à partir d'un pool des résultats de plusieurs configurations de recherche, mélangés pour ne pas influencer le jugement (`evaluation/annotation_guide.md`). Les 53 paires trouvées ensuite par la recherche e5 ont été notées par l'assistant IA (Claude) avec le même guide, dans un fichier à part (`annotations_assistant.csv`), après un contrôle à l'aveugle sur 20 paires notées par l'humain (kappa pondéré 0,72).

**Métriques d'évaluation**

- **Recherche** : précision@K et rappel@K (strict : note 2 ; large : note ≥ 1), nDCG@5, MRR, respect des contraintes ; comparaison d'un juge RAGAS (`ContextRelevance`) aux notes humaines (kappa, Spearman).
- **Réponses** : critères extraits corrects ; événements pertinents présentés ou perdus, hors sujet montrés ; contraintes respectées par les événements cités et dates écrites justes ; **RAGAS** `faithfulness` (fidélité au contexte) et `answer_relevancy` (pertinence pour la question) ; temps de réponse.

**Résultats obtenus**

- Analyse quantitative (scores globaux) :
  - **Recherche** (`mistral-embed`, 5 résultats) : avec les filtres de lieu et de période, précision@5 stricte 0,74, rappel@5 0,69, MRR 0,89 ; sans filtres, la précision tombe à 0,42 et seuls 32 % des résultats respectent la période. D'où l'extraction des filtres par le LLM. Le juge RAGAS n'est qu'en accord modéré avec l'humain (kappa pondéré 0,41).
  - **Chaîne complète v3** (17 cas) : critères corrects à 93 % ; 49 événements présentés sur 85 trouvés, **aucun événement pertinent perdu ni hors sujet présenté** (18 pertinents perdus en v2) ; contraintes géographiques, temporelles et thématiques respectées à **100 %**, aucune date fausse ; 33 secondes par question en moyenne. **RAGAS**, même juge pour la v2 et la v3 : fidélité **0,97** (0,93 en v2), réponse la moins fidèle à 0,88 (0,73 en v2) ; la pertinence (0,83 contre 0,85) ne départage pas les versions : tous les scores tiennent entre 0,76 et 0,91 (`rag.ipynb`, section 6).
- Analyse qualitative (exemples de bonnes / mauvaises réponses) : `rag.ipynb`, section 3.
  - ✅ « Un atelier pour enfants dans le Gard en février 2026 » : les 5 ateliers présentés, avec âge, prix et date.
  - ✅ « J'aime regarder le ciel la nuit » : soirées d'observation trouvées sans aucun mot-clé commun ; un spectacle « sous les étoiles » écarté à raison.
  - ✅ « Un concert de Taylor Swift à Rodez » : les 5 candidats écartés, réponse honnête.
  - ⚠️ « Un festival de musique dans l'Hérault cet été » : « aucun ne correspond », alors que l'index contient au moins 8 festivals ; la recherche e5 ne les remonte pas.
  - ⚠️ « Une activité gratuite avec des enfants » : un jardin payant pour les enfants est proposé (signalé dans la réponse).

## 8 Recommandations et perspectives

**Ce qui fonctionne bien**

- Les **filtres extraits par le LLM** garantissent le lieu et la période : 100 % des événements cités les respectent.
- Le **tri séparé**, avec une raison par événement, présente les événements pertinents sans montrer de hors sujet, et rend chaque décision lisible (raisons renvoyées par l'API).
- Les **réponses sans résultat** sont honnêtes et ne peuvent rien inventer (message fixe, sans LLM).
- Les **dates sont justes**, et chaque événement est accompagné de son lien.
- Une pile **entièrement gratuite**, et une API qui répond en une dizaine de secondes.

**Limites du POC**

- **Volumétrie** : un instantané de 29 493 événements (octobre 2025 - octobre 2026), avec une date du jour simulée ; pas de mise à jour automatique.
- **Performance** : la recherche e5 rate des événements que `mistral-embed` trouvait (festivals de Q13, piège du titre plus testé).
- **Coût et quotas** : gratuit, mais limité à une trentaine de questions par jour et une par minute ; la notation RAGAS des réponses s'étale sur plusieurs jours.
- **Évaluation** : 15 requêtes ; deux tiers des notes qui mesurent le tri v3 viennent de l'assistant IA ; juge RAGAS de la même famille que le générateur ; la v3 change à la fois le LLM, les embeddings et le tri.
- **Couverture thématique** : celle d'OpenAgenda, inégale selon les départements.

**Améliorations possibles**

- Ajout d'une **recherche par mots-clés** (BM25) combinée à la recherche sémantique, et réévaluation de la recherche avec e5 (rappel@K).
- Amélioration de la **consigne du tri** : écarter un événement dont une exigence est contredite, pas seulement non confirmée.
- Amélioration de l'évaluation : relecture humaine des notes de l'assistant, juge d'une autre famille, plus de requêtes, plusieurs passages par question pour mesurer la variance.
- Passage en production via une **mise à jour régulière de l'index** (collecte quotidienne, ajout incrémental dans HNSW), un LLM sous contrat (quotas garantis), des conversations stockées hors mémoire (Redis), et un suivi des réponses (journalisation, retours utilisateurs).

## 9 Organisation du dépôt GitHub

**Arborescence du dépôt**

```text
OC-RAG_System/
├── data/                       # non versionné : index FAISS et caches d'embeddings
├── evaluation/
│   ├── annotation_guide.md
│   ├── queries.yaml            # 15 requêtes de test et leurs contraintes
│   ├── annotations.csv         # 144 notes humaines
│   ├── annotations_assistant.csv
│   ├── annotations_assistant_controle.csv
│   ├── rag_answers_v1.json     # réponses figées de chaque version
│   ├── rag_answers_v2.json
│   ├── rag_answers_v3.json
│   └── …                       # pool, runs, caches des juges RAGAS
├── notebooks/
│   ├── open-agenda.ipynb       # collecte, nettoyage, chunking, vectorisation, index
│   ├── evaluation.ipynb        # évaluation de la recherche
│   └── rag.ipynb               # évaluation de la chaîne complète
├── src/
│   ├── open_agenda.py          # collecte, audit, nettoyage
│   ├── chunking.py             # découpage et métadonnées
│   ├── local_embeddings.py     # embeddings e5 en local
│   ├── mistral_embeddings.py   # embeddings Mistral et cache SQLite
│   ├── build_local_index.py    # reconstruction de l'index avec e5
│   ├── vector_store.py         # index FAISS, vérifications, recherche filtrée
│   ├── chatbot.py              # chaîne RAG (extraction, recherche, tri, rédaction)
│   ├── api.py                  # API REST FastAPI
│   ├── demo_api.py             # démonstration de l'API
│   ├── retrieval_eval.py       # évaluation de la recherche
│   ├── search_eval.py
│   ├── rag_eval.py             # évaluation de la chaîne complète
│   └── ragas_judge.py          # juges RAGAS
├── tests/                      # 277 tests pytest
├── pyproject.toml
├── poetry.lock
└── README.md
```

**Explication des répertoires**

| Répertoire / fichier | Contenu |
| -------------------- | ------- |
| `notebooks/`         | Démarche documentée, étape par étape, avec les résultats qui justifient chaque choix |
| `src/`               | Code de la chaîne et de l'évaluation, importé par les notebooks et l'API |
| `tests/`             | Tests hors ligne (`poetry run pytest`) ; tests sur les vraies API (Opendatasoft, Mistral) : `poetry run pytest -m integration`. Ceux de l'API Mistral échouent depuis qu'elle exige un abonnement (erreur 402). |
| `evaluation/`        | Jeu de test, annotations, réponses figées et caches des juges : les chiffres des notebooks se reproduisent sans appel au LLM |
| `data/`              | Index FAISS et caches d'embeddings, reconstruits par les notebooks et `build_local_index.py` |
| `pyproject.toml`     | Configuration du projet et dépendances Poetry |

## 10 Annexes

**Extraits du jeu de test annoté**

| Requête | Événement | Note | Commentaire |
|---|---|---|---|
| Q01 « Je cherche un concert de jazz » | Tania Margarit 5tet - Tribute to Jazz Singers (Perpignan) | 2 | |
| Q01 « Je cherche un concert de jazz » | « Jazz à vélo » la traversée de l'Occitanie | 1 | |
| Q02 « Une dégustation de vins » | Théâtre : Dégustation de vin par trois meufs qui n'y connaissent rien | 0 | piège de titre : c'est un spectacle |
| Q10 « Une randonnée dans les Pyrénées » | Aventure photo Bouquetin des Pyrénées (Arrens-Marsous) | 2 | |

**Prompt utilisé**

Prompt de tri (`TRIAGE_PROMPT`, `src/chatbot.py`), message système :

```text
Tu tries des événements trouvés par un moteur de recherche, avant de les proposer à un utilisateur.
Pour CHAQUE événement numéroté, décide s'il répond à la demande :
- keep = true si son thème correspond à ce que cherche l'utilisateur, même s'il propose d'autres activités
  en plus (un concert suivi d'un repas reste un concert) ;
- keep = false si son thème est différent. Juge sur la description et pas seulement sur le titre :
  un spectacle intitulé « Le Marché » n'est pas un marché.
Le lieu et les dates ont déjà été vérifiés par le moteur de recherche : ne les prends pas en compte.
Si la demande pose une exigence (gratuité, accessibilité, public…) que la fiche ne confirme pas, garde
l'événement : la réponse le signalera.
Rédige chaque raison en français.
```

Prompt de rédaction (`ANSWER_PROMPT`), message système :

```text
Tu es l'assistant d'une plateforme de sorties en Occitanie.
Tu réponds en français, en vouvoyant l'utilisateur, uniquement à partir des événements fournis.
Règles :
1. N'invente rien : ni événement, ni date, ni lieu, ni prix, ni lien. Si une information manque, ne la donne pas.
2. Présente TOUS les événements fournis : ils ont déjà été choisis pour répondre à la demande.
3. Pour chaque événement : titre en gras, date(s) recopiées de la ligne « Période exacte », lieu, une phrase
   de description, conditions ou prix s'ils sont indiqués, et le lien.
4. Si la question pose une exigence (gratuité, accessibilité, public…) que la fiche ne confirme pas,
   signale-le pour l'événement concerné.
5. Sois concis : une phrase d'introduction, puis une liste.
```

**Extraits de logs / exemples de réponse JSON**

Démonstration de l'API (`python src/demo_api.py`) :

```text
Question : Je cherche un concert de jazz   (10.8 s)
Critères : période : à partir du 13/03/2026
  [gardé  ] CONCERT — Rousson, le mardi 30 juin 2026  (Propose un concert de jazz malgré la mention d'atelier.)
  [gardé  ] Concert de jazz — Gaillac, le samedi 23 mai 2026  (Correspond exactement à un concert de jazz.)
  [gardé  ] Concert de Jazz swing — Saint-Césaire-de-Gauzignan, le samedi 24 octobre 2026  (…)
  [gardé  ] Concert jazz swing — Saint-Sébastien-d'Aigrefeuille, le samedi 26 septembre 2026  (…)
  [écarté ] Jam Jazz — Castanet-Tolosan, du jeudi 1 octobre 2026 au jeudi 15 octobre 2026  (Il s'agit d'une jam session, pas d'un concert.)

Question : Et à Montpellier ?   (6.2 s)
Critères : période : à partir du 13/03/2026 ; commune : Montpellier
  [écarté ] Concert à Montpellier : Debussy, Ravel, Bizet, … — Montpellier, le jeudi 30 avril 2026  (Programme de musique classique française, pas de jazz.)
  [écarté ] Georges Nounou, "Ressuscité", nouvel album — Montpellier, le samedi 17 octobre 2026  (Concert de rock/folk/chanson, pas de jazz.)
  …
Parmi les événements trouvés (période : à partir du 13/03/2026 ; commune : Montpellier), aucun ne correspond
à votre demande. Essayez de la formuler autrement, ou d'élargir la période ou la zone de recherche.
```
