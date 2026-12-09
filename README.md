# **PROJET 9** - Concevoir et Déployer un système RAG

> Assistant intelligent de recommandation d'événements culturels

## 0 Setup du projet

**Configuration** : copier `.env.example` en `.env`, puis renseigner :

| Variable | Rôle |
| -------- | ---- |
| `GROQ_API_KEY` | Clé de l'offre gratuite de Groq ([console.groq.com/keys](https://console.groq.com/keys)) : obligatoire pour `/ask` |
| `ADMIN_TOKEN` | Jeton de `POST /rebuild` (en-tête `X-Admin-Token`) ; vide, la reconstruction est désactivée |
| `DEFAULT_TODAY` | Facultatif : date simulée avec l'instantané d'évaluation (défaut : 2026-03-13) |
| `INDEX_PATH`, `LIVE_INDEX_PATH`, `EMBEDDINGS_CACHE` | Facultatifs : emplacements de l'instantané, de l'index vivant et du cache des vecteurs (défaut : `data/`) |

**Déploiement avec Docker (recommandé)**

```bash
docker compose up --build -d                     # API sur http://127.0.0.1:8000/docs
docker compose --profile test run --rm tests     # tests, dans la même image que l'API
docker compose down                              # arrêt
```

- L'image installe exactement les versions de `poetry.lock` (torch en version CPU), et contient le modèle d'embeddings à sa révision figée : le conteneur démarre sans accès à Hugging Face.
- Le dossier `data/` est monté dans le conteneur : l'index et le cache des vecteurs survivent au remplacement du conteneur.
- **Premier déploiement sans données** : l'API démarre sans index ; `POST /rebuild` le construit depuis OpenAgenda (voir [section 6](#6-api-et-endpoints-exposés)).
- **L'instantané d'évaluation** (`data/faiss_index_e5/`, 200 Mo, et `data/embeddings_e5.sqlite`, 170 Mo) n'est pas versionné, à cause de sa taille. Il doit être transmis avec le projet : une nouvelle collecte ne redonne pas les mêmes événements (voir [Reproductibilité](#tests-automatisés-et-reproductibilité)).

**Sans Docker (Poetry)**

```bash
poetry install                                   # Python 3.12, dépendances de poetry.lock
poetry run uvicorn api:app --app-dir src         # API
poetry run pytest                                # tests hors ligne
```

Le modèle `intfloat/multilingual-e5-base` (1,1 Go) est téléchargé au premier lancement. Les données (`data/`) ne sont pas versionnées : `POST /rebuild` les reconstruit, ou bien le notebook `open-agenda.ipynb` (collecte, nettoyage, découpage) suivi de `python src/build_local_index.py` (vectorisation e5 et index de l'instantané).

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

**Schémas UML**

*Diagramme de déploiement* : un conteneur Docker sert l'API ; l'index et le cache d'embeddings sont dans un volume, pour survivre au remplacement du conteneur. Les seuls services externes sont Groq (LLM) et Opendatasoft (collecte, uniquement pendant `/rebuild`).

```mermaid
flowchart LR
    U["Client HTTP<br>(navigateur, demo_api.py, curl)"]
    ADM["Administrateur"]
    subgraph C["Conteneur Docker oc-rag-system (Python 3.12, CPU)"]
        API["FastAPI + uvicorn<br>src/api.py"]
        BOT["EventChatbot<br>src/chatbot.py"]
        EMB["LocalEmbeddings e5<br>modèle figé dans l'image"]
        BLD["build_index<br>src/index_builder.py"]
    end
    subgraph V["Volume ./data"]
        IDX[("Index FAISS HNSW<br>instantané + index vivant")]
        CACHE[("Cache SQLite<br>des vecteurs")]
    end
    GROQ["Groq<br>gpt-oss-120b"]
    OA["Opendatasoft<br>(miroir OpenAgenda)"]
    U -->|"POST /ask"| API
    ADM -->|"POST /rebuild<br>X-Admin-Token"| API
    API --> BOT
    BOT -->|"3 appels par question"| GROQ
    BOT -->|"recherche filtrée"| IDX
    BOT --> EMB
    API -->|"thread d'arrière-plan"| BLD
    BLD -->|"collecte"| OA
    BLD --> EMB
    EMB <--> CACHE
    BLD -->|"écrit, puis bascule"| IDX
```

*Diagramme de classes* : les classes principales et leurs relations. Les schémas Pydantic (`SearchRequest`, `Triage`) sont les sorties structurées demandées au LLM ; ceux de l'API définissent les requêtes et réponses HTTP.

```mermaid
classDiagram
    direction LR
    class EventChatbot {
        +store : FAISS
        +today : date
        +history : list
        +ask(question) ChatbotAnswer
        +extract(question) SearchRequest
        +retrieve(request) events, criteria
        +triage(request, events) kept, verdicts
        +reset()
    }
    class SearchRequest {
        +query : str
        +city : str
        +near_city : str
        +radius_km : int
        +departments : list
        +start_date : date
        +end_date : date
    }
    class Triage {
        +verdicts : list~EventVerdict~
    }
    class EventVerdict {
        +number : int
        +keep : bool
        +reason : str
    }
    class ChatbotAnswer {
        +text : str
        +criteria : list
        +events : list
        +kept : list
        +verdicts : dict
    }
    class FAISS {
        <<LangChain>>
        +index : IndexHNSWFlat
        +docstore : passages et métadonnées
    }
    class LocalEmbeddings {
        +model : SentenceTransformer
        +embed_documents(texts)
        +embed_query(text)
    }
    class CachedEmbeddings {
        +embed_documents(texts)
        +embed_query(text)
    }
    class EmbeddingCache {
        +path : SQLite
        +get_many(texts)
        +put_many(texts, vectors)
    }
    class ChatGroq {
        <<LangChain>>
        +model : gpt-oss-120b
        +rate_limiter
    }
    class AskRequest {
        +question : str
        +session_id : str
        +today : date
    }
    class AskResponse {
        +session_id : str
        +answer : str
        +criteria : list
        +events : list~EventOut~
        +seconds : float
    }
    class RebuildRequest {
        +start : date
        +end : date
        +limit : int
    }
    class RebuildStatus {
        +status : idle, running, succeeded, failed
        +step : str
        +result : manifeste
        +error : str
    }
    EventChatbot --> FAISS : cherche dans
    EventChatbot --> ChatGroq : extraction, tri, rédaction
    EventChatbot ..> SearchRequest : produit
    EventChatbot ..> Triage : produit
    EventChatbot ..> ChatbotAnswer : renvoie
    Triage *-- EventVerdict
    FAISS --> CachedEmbeddings : vectorise la question
    CachedEmbeddings --> LocalEmbeddings : textes absents du cache
    CachedEmbeddings --> EmbeddingCache
    AskRequest ..> EventChatbot : POST /ask
    EventChatbot ..> AskResponse
    RebuildRequest ..> FAISS : POST /rebuild reconstruit
    RebuildStatus ..> RebuildRequest
```

*Diagramme de séquence de `POST /ask`* :

```mermaid
sequenceDiagram
    actor U as Utilisateur
    participant A as API (FastAPI)
    participant B as EventChatbot
    participant L as LLM (Groq)
    participant F as FAISS + e5
    U->>A: POST /ask {question, session_id?}
    A->>A: retrouve ou crée la conversation
    A->>B: ask(question)
    B->>L: 1. extraction des critères (sortie structurée SearchRequest)
    L-->>B: commune, rayon, départements, période, requête
    B->>F: 2. recherche filtrée (15 passages)
    F-->>B: passages, regroupés en 5 événements distincts
    B->>L: 3. tri (sortie structurée Triage)
    L-->>B: garder / écarter, avec une raison
    alt au moins un événement gardé
        B->>L: 4. rédaction à partir des événements gardés
        L-->>B: réponse en français, avec les liens
    else aucun événement gardé
        B->>B: message fixe, sans LLM
    end
    B-->>A: ChatbotAnswer
    A-->>U: 200 {answer, criteria, events, session_id}
```

*Diagramme de séquence de `POST /rebuild`* : la reconstruction tourne dans un thread ; l'API continue de répondre avec l'ancien index, puis bascule.

```mermaid
sequenceDiagram
    actor ADM as Administrateur
    participant A as API (FastAPI)
    participant T as Thread de reconstruction
    participant O as Opendatasoft
    participant E as e5 + cache SQLite
    participant D as Volume data/
    ADM->>A: POST /rebuild {start, end, limit} + X-Admin-Token
    A->>A: vérifie le jeton (403), une seule reconstruction (409)
    A->>T: démarre
    A-->>ADM: 202 {status: running}
    T->>O: collecte des événements de la fenêtre
    T->>T: nettoyage, découpage en passages
    T->>E: vectorisation (passages déjà en cache : sans calcul)
    T->>T: index HNSW, vérifications d'exhaustivité et d'intégrité
    alt toutes les vérifications passent
        T->>D: écrit faiss_index_live.tmp, puis échange les dossiers (l'ancien devient .previous)
        T->>A: bascule l'index servi (nouvelles conversations)
    else échec
        T->>A: status failed, l'ancien index reste servi
    end
    ADM->>A: GET /rebuild/status
    A-->>ADM: {status, step, result, error}
```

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
| API                 | FastAPI + uvicorn        | Endpoints `/ask`, `/rebuild`, `/health` |
| Conteneurisation    | Docker, Docker Compose   | Image de l'API et image de test, construites depuis `poetry.lock` |
| Tests               | pytest                   | Tests hors ligne (LLM, collecte et embeddings factices) |
| Intégration continue | GitHub Actions          | Tests dans l'image Docker, démarrage de l'API, à chaque push |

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
docker compose up --build              # ou, sans Docker : uvicorn api:app --app-dir src
```

L'index FAISS et le modèle d'embeddings sont chargés au démarrage (environ 15 secondes). La documentation interactive (Swagger) est sur http://127.0.0.1:8000/docs. Installation et déploiement : [section 0](#0-setup-du-projet).

**Deux index.** L'*instantané d'évaluation* (`data/faiss_index_e5`, octobre 2025 - octobre 2026) n'est jamais modifié par l'API : les notebooks et les réponses figées en dépendent. `POST /rebuild` écrit un *index vivant* (`data/faiss_index_live`). Au démarrage, l'API sert l'index vivant s'il existe, sinon l'instantané, sinon aucun (elle démarre quand même, et `/ask` demande de lancer `/rebuild`). La date du jour par défaut suit l'index : le 13 mars 2026 avec l'instantané, la vraie date avec l'index vivant.

**Endpoints clés**

| Méthode  | Endpoint                 | Description                                                          |
| -------- | ------------------------ | -------------------------------------------------------------------- |
| `POST`   | `/ask`                   | Question utilisateur, réponse du système et événements trouvés       |
| `POST`   | `/rebuild`               | Reconstruit l'index depuis OpenAgenda, en arrière-plan (jeton d'administration) |
| `GET`    | `/rebuild/status`        | Avancement de la reconstruction : étape, résultat ou erreur          |
| `GET`    | `/health`                | État du service : modèle, index servi, conversations, reconstruction |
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

// Requête /rebuild (en-tête X-Admin-Token : valeur de ADMIN_TOKEN) ; tous les champs sont facultatifs
{
  "start": "2026-12-04",      // début de la fenêtre de collecte (défaut : aujourd'hui)
  "end": "2027-12-04",        // fin (défaut : un an après le début)
  "limit": 300                // nombre maximal d'événements (démonstration ; défaut : tous)
}

// Réponse 202 /rebuild, puis GET /rebuild/status jusqu'à "succeeded" ou "failed"
{
  "status": "running",        // idle, running, succeeded, failed
  "step": "vectorisation",    // collecte, nettoyage, découpage, vectorisation, vérification, enregistrement
  "started_at": "2026-12-04T10:00:00+00:00",
  "result": null,             // à la fin : manifeste du nouvel index (fenêtre, événements, passages, retirés par règle)
  "error": null
}
```

**La reconstruction (`POST /rebuild`, `src/index_builder.py`)** reprend la chaîne du notebook `open-agenda.ipynb` : collecte Opendatasoft, nettoyage, découpage, vectorisation e5, index HNSW, puis les vérifications d'exhaustivité et d'intégrité de la section 5.
- **Sûre** : le nouvel index n'est enregistré que si toutes les vérifications passent. Il est écrit à côté de l'ancien, puis les dossiers sont échangés (l'ancien est gardé en `faiss_index_live.previous`). Un échec laisse l'index servi intact, et l'erreur est lisible dans `/rebuild/status`.
- **Sans interruption** : elle tourne dans un thread ; `/ask` continue de répondre avec l'ancien index. Les nouvelles conversations utilisent ensuite le nouvel index ; les conversations en cours gardent le leur.
- **Incrémentale pour la vectorisation** : les passages inchangés viennent du cache SQLite, seuls les nouveaux sont vectorisés. Une reconstruction complète depuis un cache vide prend environ 2 heures sur processeur ; `limit` permet une démonstration en quelques minutes.
- **Protégée** : en-tête `X-Admin-Token` comparé à `ADMIN_TOKEN` en temps constant ; sans `ADMIN_TOKEN`, l'endpoint est désactivé. Une seule reconstruction à la fois.

**Exemple d'appel API**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Un concert de jazz"}'
```

Sous Windows, envoyer le corps en UTF-8 (fichier `-d @question.json`) ou utiliser le script de démonstration, qui enchaîne une question et une question de suivi : `python src/demo_api.py`.

**Démonstration** : « Je cherche un concert de jazz » renvoie 4 concerts de jazz en 11 secondes (une jam session écartée au tri) ; « Et à Montpellier ? », dans la même conversation, est compris comme « concert de jazz à Montpellier » et répond en 6 secondes qu'aucun des 5 concerts trouvés à Montpellier n'est du jazz, avec la raison de chaque rejet.

**Tests effectués et documentés**

- `tests/test_api.py` (27 tests, sans réseau : vrai chatbot et vrai index d'échantillon, LLM et reconstruction factices) :
  - `/ask` : réponse et événements gardés ou écartés au tri, date par défaut, conversation de suivi, conversation inconnue ou terminée, oubli des plus anciennes conversations, requêtes invalides (422), erreurs du service LLM (503), démarrage sans index, démarrage sans clé `GROQ_API_KEY` ;
  - `/rebuild` : bascule sur le nouvel index (nouvelles conversations sur le nouvel index, conversations en cours conservées, date du jour réelle), échec qui garde l'ancien index, une seule reconstruction à la fois (409) pendant que `/ask` reste disponible, jeton absent ou faux (403), endpoint désactivé sans `ADMIN_TOKEN` (503), fenêtre ou limite invalide (422).
- `tests/test_index_builder.py` (4 tests) : la chaîne complète sur l'échantillon (étapes, manifeste, rechargement), l'ancien index gardé en `.previous`, un échec qui laisse l'index en place, la fenêtre par défaut.
- Démarche complète des tests et de la vérification du déploiement : [Tests automatisés et reproductibilité](#tests-automatisés-et-reproductibilité).

**Gestion des erreurs / limitations**

| Situation | Réponse |
| --------- | ------- |
| Requête invalide (question vide ou de plus de 500 caractères, date mal formée, fenêtre de reconstruction inversée) | `422` |
| `session_id` inconnu ou expiré (100 conversations gardées en mémoire au plus) | `404` |
| Aucun index chargé (premier déploiement sans données) | `503`, « construisez-le avec POST /rebuild » |
| Quota du LLM atteint (Groq, offre gratuite) | `503`, en-tête `Retry-After: 60` |
| Clé d'API refusée | `503`, message explicite |
| `GROQ_API_KEY` absente | L'API démarre (`/health`, `/rebuild`) ; `/ask` répond `503`, « ajoutez-la au fichier .env » |
| `/rebuild` sans jeton ou avec un jeton faux | `403` |
| `/rebuild` alors qu'une reconstruction est en cours | `409` |
| `/rebuild` sans `ADMIN_TOKEN` configuré | `503` (endpoint désactivé) |
| Échec de la reconstruction (collecte, vérifications…) | `/rebuild/status` : `failed` et message ; l'ancien index reste servi |
| Autre erreur | `500` |

- **Quotas gratuits de Groq** (`openai/gpt-oss-120b`) : 1 000 requêtes par jour, 8 000 tokens par minute, et un plafond de tokens par jour (200 000 mesurés pour `gpt-oss-20b`). Chaque question fait 3 appels au LLM (extraction des critères, tri, rédaction), soit environ 6 000 tokens : au-delà d'une question par minute, le client attend le délai indiqué par Groq. Toutes les conversations partagent le même limiteur de débit.
- **Embeddings calculés en local** (`intfloat/multilingual-e5-base`) : gratuits et sans limite ; le modèle est chargé depuis le disque au démarrage, sans appel réseau une fois téléchargé.
- **Les conversations sont gardées en mémoire** : elles sont perdues au redémarrage, et ne sont pas partagées entre plusieurs processus.
- **Image Docker de 4,5 Go** : torch (version CPU), le modèle d'embeddings (1,1 Go), et les bibliothèques d'évaluation (RAGAS), gardées pour que l'image corresponde exactement à `poetry.lock`.

### Tests automatisés et reproductibilité

**Tests automatisés** : 295 tests pytest, tous hors ligne (LLM, collecte et embeddings factices), en 15 à 25 secondes.

| Fichier | Ce qui est vérifié |
| ------- | ------------------ |
| `test_preprocessing.py`, `test_chunking.py`, `test_dataset_quality.py` | Décodage, normalisation, règles de nettoyage, audit ; en-tête et taille des passages, chevauchement, métadonnées |
| `test_mistral_embeddings.py`, `test_local_embeddings.py` | Lots, cache SQLite (reprise, pas de mélange entre modèles), préfixes e5, révision du modèle identique dans le code et le `Dockerfile` |
| `test_vector_store.py` | Index FAISS, vérifications d'exhaustivité, filtres de lieu et de période |
| `test_chatbot.py` | Extraction, filtres, regroupement des doublons, tri, dates en toutes lettres, repli sur une sortie illisible, erreurs du LLM propagées |
| `test_retrieval_eval.py`, `test_rag_eval.py` | Métriques, contraintes, cache des réponses et des juges |
| `test_api.py`, `test_index_builder.py` | API (27 tests) et reconstruction de l'index (4 tests), voir plus haut |

Trois façons de les lancer, du poste de développement à l'intégration continue :

```bash
poetry run pytest                                # environnement local
docker compose --profile test run --rm tests     # dans l'image Docker de test (mêmes dépendances que l'API)
                                                 # GitHub Actions (.github/workflows/ci.yml), à chaque push :
                                                 #   tests dans l'image, puis démarrage de l'API et /health
```

Les tests d'intégration (`pytest -m integration`) interrogent les vraies API : Opendatasoft, et Mistral, qui exige désormais un abonnement (erreur 402).

**Vérification du déploiement local** (Docker Desktop, 4 décembre 2026) :

| Vérification | Résultat |
| ------------ | -------- |
| `docker compose up`, avec l'instantané d'évaluation | Conteneur `healthy`, API prête en 6 s ; « Que faire à Toulouse ce week-end ? » répond en 12,4 s avec les 5 mêmes événements que l'évaluation v3, faite sous Windows hors Docker |
| Premier déploiement, dossier `data/` vide | `/ask` répond `503` (« construisez-le avec POST /rebuild ») ; `/rebuild` sans jeton : `403`, pendant une reconstruction : `409` ; 300 événements collectés et 549 passages vectorisés et vérifiés en 96 s, puis bascule |
| Redémarrage du conteneur sur le même volume | Index vivant rechargé en 8 s ; « Un concert ce mois-ci à Toulouse ? » répond en 11,4 s avec des concerts de décembre 2026 |
| Tests dans l'image | 293 tests passent |
| Copie propre du dépôt (fichiers versionnés seulement, 2,3 Mo : sans `data/`, `.env` ni `.venv`) | Les deux images se construisent ; les 293 tests passent |
| Vecteurs e5 calculés dans Docker (Linux) et sous Windows, 15 questions et 200 passages | Identiques au bruit de calcul près : cosinus ≥ 0,9999998 ; aussi identiques à ceux du cache de l'index d'évaluation |

**Ce qui rend le système reproductible**

- **Environnement figé** : Python 3.12.7, versions exactes de `poetry.lock` (installées sans nouvelle résolution, puis contrôlées par `pip check`), torch 2.14.1 en version CPU, modèle e5 à une révision figée (commit du Hub), téléchargé dans l'image.
- **Recherche déterministe** : mêmes vecteurs d'un environnement à l'autre, index HNSW sauvegardé et vérifié, cache des vecteurs indexé par `sha256(modèle + texte)`.
- **Évaluation rejouable sans LLM** : les réponses de chaque version et les scores des juges sont figés dans `evaluation/` ; les notebooks les relisent sans appeler le LLM (`RUN_CHAIN = False`, `RUN_JUDGE = False`).

**Ce qui ne l'est pas, et comment on le compense**

- **Le LLM n'est pas déterministe**, malgré la température 0 : une même question peut donner des critères ou un tri différents. Compensé par les réponses figées par version.
- **Les données OpenAgenda évoluent** : une nouvelle collecte ne redonne pas l'instantané d'octobre 2025 - octobre 2026. Les notebooks ont besoin de l'instantané (`data/faiss_index_e5/` et `data/embeddings_e5.sqlite`, 370 Mo, non versionnés), qui doit être transmis avec le projet.
- **Les quotas gratuits de Groq** limitent le nombre de questions par jour, et donc la vitesse d'une réévaluation complète.
- **Piège de configuration** : `docker run --env-file .env` transmet les guillemets autour des valeurs (`GROQ_API_KEY='…'`), et la clé est alors refusée (erreur 401). `docker compose` les retire : utiliser `docker compose`, ou écrire les valeurs sans guillemets.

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

- **Volumétrie** : l'évaluation porte sur un instantané de 29 493 événements (octobre 2025 - octobre 2026), avec une date du jour simulée. `POST /rebuild` permet de servir des données à jour, mais une reconstruction complète depuis un cache vide prend environ 2 heures sur processeur, et elle n'est pas planifiée automatiquement.
- **Performance** : la recherche e5 rate des événements que `mistral-embed` trouvait (festivals de Q13, piège du titre plus testé).
- **Coût et quotas** : gratuit, mais limité à une trentaine de questions par jour et une par minute ; la notation RAGAS des réponses s'étale sur plusieurs jours.
- **Évaluation** : 15 requêtes ; deux tiers des notes qui mesurent le tri v3 viennent de l'assistant IA ; juge RAGAS de la même famille que le générateur ; la v3 change à la fois le LLM, les embeddings et le tri.
- **Couverture thématique** : celle d'OpenAgenda, inégale selon les départements.

**Améliorations possibles**

- Ajout d'une **recherche par mots-clés** (BM25) combinée à la recherche sémantique, et réévaluation de la recherche avec e5 (rappel@K).
- Amélioration de la **consigne du tri** : écarter un événement dont une exigence est contredite, pas seulement non confirmée.
- Amélioration de l'évaluation : relecture humaine des notes de l'assistant, juge d'une autre famille, plus de requêtes, plusieurs passages par question pour mesurer la variance.
- Passage en production via :
  - une **reconstruction planifiée** (appel quotidien de `POST /rebuild` par un ordonnanceur), et, pour aller plus vite, un ajout incrémental des nouveaux événements dans l'index HNSW plutôt qu'une reconstruction complète ;
  - un **LLM sous contrat** (quotas garantis) et un GPU pour la vectorisation ;
  - des **conversations stockées hors mémoire** (Redis), pour lancer plusieurs instances de l'API derrière un répartiteur de charge ;
  - la publication de l'image Docker dans un registre par l'intégration continue, et un déploiement sur un hébergeur de conteneurs ;
  - un **suivi des réponses** (journalisation, temps de réponse, retours utilisateurs).

## 9 Organisation du dépôt GitHub

**Arborescence du dépôt**

```text
OC-RAG_System/
├── .github/workflows/ci.yml    # intégration continue : tests dans Docker, démarrage de l'API
├── data/                       # non versionné : index FAISS et caches d'embeddings (volume Docker)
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
│   ├── build_local_index.py    # revectorisation de l'instantané avec e5
│   ├── index_builder.py        # reconstruction de l'index depuis OpenAgenda (POST /rebuild)
│   ├── vector_store.py         # index FAISS, vérifications, recherche filtrée
│   ├── chatbot.py              # chaîne RAG (extraction, recherche, tri, rédaction)
│   ├── api.py                  # API REST FastAPI
│   ├── demo_api.py             # démonstration de l'API
│   ├── retrieval_eval.py       # évaluation de la recherche
│   ├── search_eval.py
│   ├── rag_eval.py             # évaluation de la chaîne complète
│   └── ragas_judge.py          # juges RAGAS
├── tests/                      # tests pytest hors ligne
├── .dockerignore
├── .env.example                # variables d'environnement à copier en .env
├── docker-compose.yml          # services api et tests
├── Dockerfile                  # images runtime (API) et test
├── pyproject.toml
├── poetry.lock
└── README.md                   # rapport technique et documentation
```

**Explication des répertoires**

| Répertoire / fichier | Contenu |
| -------------------- | ------- |
| `notebooks/`         | Démarche documentée, étape par étape, avec les résultats qui justifient chaque choix |
| `src/`               | Code de la chaîne et de l'évaluation, importé par les notebooks et l'API |
| `tests/`             | Tests hors ligne (`poetry run pytest`) ; tests sur les vraies API (Opendatasoft, Mistral) : `poetry run pytest -m integration`. Ceux de l'API Mistral échouent depuis qu'elle exige un abonnement (erreur 402). |
| `evaluation/`        | Jeu de test, annotations, réponses figées et caches des juges : les chiffres des notebooks se reproduisent sans appel au LLM |
| `data/`              | Index FAISS et caches d'embeddings : instantané d'évaluation (notebooks, `build_local_index.py`) et index vivant (`POST /rebuild`) |
| `Dockerfile`, `docker-compose.yml` | Image de l'API, image de test, déploiement local |
| `.github/workflows/` | Intégration continue (GitHub Actions) |
| `pyproject.toml`, `poetry.lock` | Configuration du projet et versions exactes des dépendances |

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
