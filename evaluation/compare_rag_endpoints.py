import argparse
import json
import time
from datetime import datetime, timezone
from typing import Any

import httpx


def _request(
    client: httpx.Client,
    base_url: str,
    path: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    started_at = time.perf_counter()
    response = client.post(f"{base_url}{path}", json=payload)
    elapsed_ms = (time.perf_counter() - started_at) * 1000
    response.raise_for_status()
    body = response.json()
    result_data = {
        "latency_ms": round(elapsed_ms, 2),
        "llm_calls": int(response.headers.get("x-llm-calls", body.get("llm_calls", 0))),
        "answer": body["answer"],
        "sources": body["sources"],
        "source_ids": [source["id"] for source in body["sources"]],
        "cache": response.headers.get("x-response-cache", "UNKNOWN"),
    }
    for key in (
        "mode",
        "intent",
        "classification_fallback",
        "retry_used",
        "cache_hit",
    ):
        if key in body:
            result_data[key] = body[key]
    return result_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare /rag/chat with the LangGraph /rag/agent endpoint."
    )
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--query", required=True)
    parser.add_argument(
        "--mode",
        choices=("vector", "sparse", "hybrid", "hybrid+rerank"),
        default="hybrid+rerank",
        help="Retrieval mode for the /rag/chat baseline; the agent chooses automatically.",
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    payload: dict[str, Any] = {
        "query": args.query,
        "top_k": 5,
        "now": datetime.now(timezone.utc).isoformat(),
    }
    with httpx.Client(timeout=120) as client:
        chat = _request(
            client,
            base_url,
            "/api/v1/rag/chat",
            {**payload, "mode": args.mode},
        )
        agent = _request(
            client,
            base_url,
            "/api/v1/rag/agent",
            payload,
        )

    chat_ids = set(chat["source_ids"])
    agent_ids = set(agent["source_ids"])
    union = chat_ids | agent_ids
    report = {
        "query": args.query,
        "source_id_jaccard": (
            round(len(chat_ids & agent_ids) / len(union), 3) if union else 1.0
        ),
        "rag_chat": chat,
        "rag_agent": agent,
        "quality_review": (
            "Compare the two answers and their cited sources against the "
            "retrieved incident records; no automatic relevance labels are used."
        ),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
