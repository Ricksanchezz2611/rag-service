import json
import os
import urllib.request

BASE_URL = os.getenv("RAG_SERVICE_URL", "http://127.0.0.1:8000")

def post_json(path : str, payload : dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={
            "Content-Type" : "application/json"
        },
        method = "POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))

def main() -> None:
    docs = [
        {
            "source": "deploy_runbook.md",
            "doc_type": "runbook",
            "content": (
                "Production deployments freeze on Fridays after 16:00 IST unless an active "
                "severity-1 incident requires a hotfix with engineering lead approval. "
                "Always verify database migrations and health checks before shifting traffic."
            ),
        },
        {
            "source": "local_dev_guide.md",
            "doc_type": "docs",
            "content": (
                "Start the PostgreSQL pgvector container with Docker Compose before running "
                "uvicorn app.main:app --reload inside the activated virtual environment."
            ),
        },
        {
            "source": "incident_escalation.md",
            "doc_type": "runbook",
            "content": (
                "Escalate severity-1 production incidents to the on-call backend lead within "
                "15 minutes and post status updates every 30 minutes until resolved."
            ),
        },
    ]

    for doc in docs:
        ingested = post_json("/ingest", doc)
        print("Ingested:", ingested)

    result = post_json(
        "/query",
        {
            "question": "What is the rule for deploying on Fridays?",
            "doc_type": "runbook",
            "top_k": 3,
        },
    )
    print("Query response: \n", json.dumps(result, indent = 2))

if __name__ == "__main__":
    main()