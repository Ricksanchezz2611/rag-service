import json
import os
import urllib.request
from pathlib import Path

BASE_URL = os.getenv("RAG_SERVICE_URL", "http://127.0.0.1:8000").rstrip("/")
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"


def post_json(path: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    docs = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    print(f"Loaded {len(docs)} documents from {DATA_FILE}")

    for idx, doc in enumerate(docs, start=1):
        ingested = post_json("/ingest", doc)
        print(f"[{idx}/{len(docs)}] Ingested {doc['source']} ({doc['doc_type']}):", ingested)

    result = post_json(
        "/query",
        {
            "question": "What is the rule for deploying on Fridays?",
            "doc_type": "runbook",
            "top_k": 3,
        },
    )
    print("Query response:\n", json.dumps(result, indent=2))


if __name__ == "__main__":
    main()