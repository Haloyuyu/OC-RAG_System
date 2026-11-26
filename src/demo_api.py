"""Démonstration de l'API : une question, puis une question de suivi dans la même conversation.

Le serveur doit tourner (`uvicorn api:app --app-dir src`). Usage : python src/demo_api.py [URL de l'API]
Compter environ 1 à 2 minutes par question avec le quota Mistral actuel (2 requêtes par minute).
"""

import sys

import httpx

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
QUESTIONS = ["Je cherche un concert de jazz", "Et à Montpellier ?"]


def show(body):
    print(f"\nQuestion : {body['question']}   ({body['seconds']} s)")
    print(f"Critères : {' ; '.join(body['criteria'])}")
    for event in body["events"]:
        mark = "gardé  " if event["kept"] else "écarté "
        print(f"  [{mark}] {event['title'][:70]} — {event['city']}, {event['dates']}  ({event['reason']})")
    print(f"\n{body['answer']}\n" + "-" * 100)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with httpx.Client(base_url=BASE_URL, timeout=300) as client:
        print("GET /health :", client.get("/health").json())
        session_id = None
        for question in QUESTIONS:
            response = client.post("/ask", json={"question": question, "session_id": session_id})
            if response.status_code != 200:
                print(f"\nPOST /ask : erreur {response.status_code} — {response.json()['detail']}")
                return
            body = response.json()
            session_id = body["session_id"]
            show(body)


if __name__ == "__main__":
    main()
