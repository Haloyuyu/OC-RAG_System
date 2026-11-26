# **PROJET 9** - Concevoir et Déployer un système RAG

> Assistant intelligent de recommandation d'événements culturels

## 0 Setup du projet
```bash
poetry install
poetry env use python
```

## 1 Objectifs du projet

**Contexte**

_Présenter la mission confiée par Puls-Events._

**Problématique**

_En quoi un système RAG répond-il aux besoins métier ?_

**Objectif du POC**

_Ce que l'on cherche à démontrer : faisabilité technique, valeur métier, performance._

**Périmètre**

| Élément             | Valeur |
| ------------------- | ------ |
| Zone géographique   |        |
| Période d'événements |        |
| Données utilisées   |        |

## 2 Architecture du système

**Schéma global**

```mermaid
flowchart LR
    A[API Open Agenda] --> B[Prétraitement / nettoyage]
    B --> C[Chunking]
    C --> D[Embeddings Mistral]
    D --> E[(Index Faiss)]
    F[Utilisateur] --> G[API REST]
    G --> H[Chaîne LangChain]
    H -->|recherche| E
    H --> I[LLM Mistral]
    I --> G
```

**Technologies utilisées**

| Composant           | Technologie              | Rôle |
| ------------------- | ------------------------ | ---- |
| Langage             | Python 3.12              |      |
| Gestion des dépendances | Poetry               |      |
| Source de données   | API Open Agenda          |      |
| Embeddings          | Mistral (`mistralai`)    |      |
| Base vectorielle    | Faiss (`faiss-cpu`)      |      |
| Orchestration LLM   | LangChain                |      |
| API                 | FastAPI / Flask          |      |

## 3 Préparation et vectorisation des données

**Source de données**

_API Open Agenda : paramètres utilisés, filtres appliqués._

**Nettoyage**

_Exemples d'anomalies corrigées, méthodes utilisées._

**Chunking**

_Raison du découpage, taille choisie._

**Embedding**

- Modèle utilisé :
- Dimensionnalité :
- Logique de batch :
- Format des vecteurs :

## 4 Choix du modèle NLP

**Modèle sélectionné**

**Pourquoi ce modèle ?**

_Critères : coût, qualité, compatibilité LangChain…_

**Prompting**

_Prompt de base / structure (voir [Annexes](#310-annexes))._

**Limites du modèle**

## 5 Construction de la base vectorielle

**Index Faiss utilisé**

**Stratégie de persistance**

- Format de sauvegarde :
- Nommage :

**Métadonnées associées**

_Ce qui est conservé pour chaque document._

## 6 API et endpoints exposés

**Framework utilisé** : FastAPI (`src/api.py`), servi par uvicorn.

**Lancement**

```bash
uvicorn api:app --app-dir src        # depuis la racine du projet
```

L'index FAISS est chargé au démarrage. La documentation interactive (Swagger) est sur http://127.0.0.1:8000/docs.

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
  "answer": "Ce week-end à Toulouse, voici … ",
  "criteria": ["période : du 14/03/2026 au 15/03/2026", "commune : Toulouse"],
  "events": [
    {
      "uid": "76365668", "title": "Le ciel nous vengera. Nicolas Daubanes.",
      "dates": "du mercredi 4 mars 2026 au dimanche 2 août 2026",
      "city": "Toulouse", "location": "Le Castelet", "url": "https://openagenda.com/…",
      "score": 0.723, "kept": true, "reason": "…"   // raison du tri, rédigée par le LLM
    }
  ],
  "seconds": 95.3
}
```

**Exemple d'appel API**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Un concert de jazz"}'
```

Sous Windows, envoyer le corps en UTF-8 (fichier `-d @question.json`) ou utiliser le script de démonstration, qui enchaîne une question et une question de suivi : `python src/demo_api.py`.

**Tests effectués et documentés**

`tests/test_api.py` (15 tests, sans appel à Mistral : vrai chatbot et vrai index d'échantillon, LLM factice) : réponse et événements gardés ou écartés au tri, date par défaut, conversation de suivi, conversation inconnue ou terminée, oubli des plus anciennes conversations, requêtes invalides (422), erreurs Mistral.

**Gestion des erreurs / limitations**

| Situation | Réponse |
| --------- | ------- |
| Requête invalide (question vide ou de plus de 500 caractères, date mal formée) | `422` |
| `session_id` inconnu ou expiré (100 conversations gardées en mémoire au plus) | `404` |
| Quota Mistral atteint | `503`, en-tête `Retry-After: 60` |
| Clé ou abonnement Mistral refusé | `503`, message explicite |
| Autre erreur | `500` |

- **Temps de réponse : 1 à 2 minutes par question.** Chaque question fait 3 appels au LLM (extraction des critères, tri, rédaction), avec un quota de 2 requêtes par minute. Toutes les conversations partagent le même limiteur de débit.
- **Les conversations sont gardées en mémoire** : elles sont perdues au redémarrage, et ne sont pas partagées entre plusieurs processus.

## 7 Évaluation du système

**Jeu de test annoté**

- Nombre d'exemples :
- Méthode d'annotation :

**Métriques d'évaluation**

_Exemples : similarité sémantique, taux de couverture des réponses, score de satisfaction (subjectif)._

**Résultats obtenus**

- Analyse quantitative (scores globaux) :
- Analyse qualitative (exemples de bonnes / mauvaises réponses) :

## 8 Recommandations et perspectives

**Ce qui fonctionne bien**

**Limites du POC**

_Volumétrie, performance, coût, couverture thématique…_

**Améliorations possibles**

- Ajout de…
- Amélioration de…
- Passage en production via…

## 9 Organisation du dépôt GitHub

**Arborescence du dépôt**

```text
OC-RAG_System/
├── notebooks/
│   └── dataprocessing.ipynb
├── pyproject.toml
├── poetry.lock
└── README.md
```

**Explication des répertoires**

| Répertoire / fichier | Contenu |
| -------------------- | ------- |
| `notebooks/`         | Notebooks d'exploration et de préparation des données |
| `pyproject.toml`     | Configuration du projet et dépendances Poetry |

## 10 Annexes

**Extraits du jeu de test annoté**

**Prompt utilisé**

**Extraits de logs / exemples de réponse JSON**
