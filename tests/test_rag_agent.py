from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
import app.services.rag_agent as rag_agent_service
from sqlalchemy import delete, select

from app.api import routes
from app.core.config import settings
from app.db.models import DailyRequestCounter, IpRateLimitCounter, PublicResponseCache
from app.db.session import SessionLocal
from app.main import app
from app.schemas.rag import RagResponse
from app.schemas.search import SearchRequest, SearchResponse, SearchResultItem
from app.services.rag import (
    CompletionService,
    INSUFFICIENT_EVIDENCE,
    INSUFFICIENT_EVIDENCE_MESSAGE,
)
from app.services.tracing import TracingService


class FakeCompletionService:
    def __init__(
        self,
        *,
        intent: str = "general",
        answers: list[str] | None = None,
        rewritten_query: str = "customs semiconductor documentation hold",
        completion_error: Exception | None = None,
        classification_error: Exception | None = None,
    ):
        self.intent = intent
        self.answers = list(answers or ["The incident is documented [1]."])
        self.rewritten_query = rewritten_query
        self.completion_error = completion_error
        self.classification_error = classification_error
        self.classified_queries: list[str] = []
        self.rewrite_inputs: list[tuple[str, str]] = []
        self.completed_queries: list[str] = []

    def classify_intent(self, query, *, before_llm_call=None):
        if before_llm_call is not None:
            before_llm_call()
        self.classified_queries.append(query)
        if self.classification_error is not None:
            raise self.classification_error
        return self.intent

    def rewrite_query(
        self,
        original_query,
        previous_search_query,
        *,
        before_llm_call=None,
    ):
        if before_llm_call is not None:
            before_llm_call()
        self.rewrite_inputs.append((original_query, previous_search_query))
        return self.rewritten_query

    def complete(self, query, _search_response, *, before_llm_call=None):
        if before_llm_call is not None:
            before_llm_call()
        self.completed_queries.append(query)
        if self.completion_error is not None:
            raise self.completion_error
        return self.answers.pop(0)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "PUBLIC_MODE", False)
    monkeypatch.setattr(settings, "CLIENT_IP_SOURCE", "peer")
    with TestClient(app, client=("192.0.2.10", 50000)) as test_client:
        yield test_client


@pytest.fixture
def public_client(monkeypatch):
    monkeypatch.setattr(settings, "PUBLIC_MODE", True)
    monkeypatch.setattr(settings, "CLIENT_IP_SOURCE", "peer")
    monkeypatch.setattr(settings, "PUBLIC_IP_REQUEST_LIMIT", 10)
    monkeypatch.setattr(settings, "PUBLIC_DAILY_REQUEST_LIMIT", 1)
    with TestClient(app, client=("192.0.2.11", 50000)) as test_client:
        with SessionLocal() as db:
            db.execute(delete(PublicResponseCache))
            db.execute(delete(IpRateLimitCounter))
            db.execute(delete(DailyRequestCounter))
            db.commit()
        yield test_client


def search_response(request: SearchRequest) -> SearchResponse:
    return SearchResponse(
        query=request.query,
        mode=request.mode,
        total_candidates=1,
        results=[
            SearchResultItem(
                id=uuid4(),
                title="Semiconductor customs inspection hold",
                content="Documentation review delayed the shipment.",
                category="customs",
                region="EU-West",
                severity_level=5,
                occurred_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
                final_score=0.9,
            )
        ],
    )


def install_agent_fakes(monkeypatch, service):
    retrieval_requests: list[SearchRequest] = []

    def fake_retrieve(_db, request):
        retrieval_requests.append(request)
        return search_response(request)

    monkeypatch.setattr(routes, "completion_service", service)
    monkeypatch.setattr(routes, "retrieve", fake_retrieve)
    return retrieval_requests


def agent_payload(query="What happened to the semiconductor shipment?"):
    return {"query": query, "top_k": 5}


def test_agent_uses_hybrid_for_general_questions_and_reports_metrics(
    client, monkeypatch
):
    service = FakeCompletionService()
    requests = install_agent_fakes(monkeypatch, service)

    response = client.post("/api/v1/rag/agent", json=agent_payload())

    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "general"
    assert data["classification_fallback"] is False
    assert data["mode"] == "hybrid"
    assert data["retry_used"] is False
    assert data["llm_calls"] == 2
    assert data["latency_ms"] >= 0
    assert data["answer"] == "The incident is documented [1]."
    assert data["sources"][0]["citation"] == 1
    assert requests[0].mode == "hybrid"
    assert service.completed_queries == [agent_payload()["query"]]
    assert response.headers["x-llm-calls"] == "2"


def test_agent_enforces_public_query_length(client):
    response = client.post(
        "/api/v1/rag/agent",
        json=agent_payload("x" * 501),
    )

    assert response.status_code == 422


def test_agent_reranks_recency_and_severity_questions_only(client, monkeypatch):
    service = FakeCompletionService(intent="recency_severity")
    requests = install_agent_fakes(monkeypatch, service)

    response = client.post(
        "/api/v1/rag/agent",
        json=agent_payload("What is the latest critical customs incident?"),
    )

    assert response.status_code == 200
    assert response.json()["intent"] == "recency_severity"
    assert response.json()["mode"] == "hybrid+rerank"
    assert requests[0].mode == "hybrid+rerank"


def test_agent_rewrites_once_retries_and_answers_original_question(
    client, monkeypatch
):
    original_query = "Why was the semiconductor shipment delayed?"
    service = FakeCompletionService(
        answers=[INSUFFICIENT_EVIDENCE, "The documents were reviewed [1]."]
    )
    requests = install_agent_fakes(monkeypatch, service)

    response = client.post(
        "/api/v1/rag/agent",
        json=agent_payload(original_query),
    )

    assert response.status_code == 200
    data = response.json()
    assert data["retry_used"] is True
    assert data["llm_calls"] == 4
    assert data["answer"] == "The documents were reviewed [1]."
    assert [item.query for item in requests] == [
        original_query,
        service.rewritten_query,
    ]
    assert service.rewrite_inputs == [(original_query, original_query)]
    assert service.completed_queries == [original_query, original_query]


def test_agent_traces_each_graph_step_including_one_retry(client, monkeypatch):
    class RecordingTraceClient:
        def __init__(self):
            self.names = []
            self.observations = []

        @contextmanager
        def start_as_current_observation(self, **options):
            self.names.append(options["name"])
            updates = []
            self.observations.append({"options": options, "updates": updates})
            yield SimpleNamespace(update=lambda **kwargs: updates.append(kwargs))

    tracer = TracingService()
    trace_client = RecordingTraceClient()
    tracer._client = trace_client
    monkeypatch.setattr(routes, "tracing", tracer)
    monkeypatch.setattr(rag_agent_service, "tracing", tracer)
    service = FakeCompletionService(
        answers=[INSUFFICIENT_EVIDENCE, "The documents were reviewed [1]."]
    )
    install_agent_fakes(monkeypatch, service)

    response = client.post("/api/v1/rag/agent", json=agent_payload())

    assert response.status_code == 200
    assert response.json()["retry_used"] is True
    assert trace_client.names == [
        "rag-agent",
        "classify",
        "retrieve",
        "generate",
        "rewrite",
        "retrieve",
        "generate",
    ]
    root_observation = trace_client.observations[0]
    assert root_observation["options"]["input"] == {
        "query": agent_payload()["query"],
        "top_k": 5,
    }
    assert any(
        "output" in update for update in root_observation["updates"]
    )
    retrieval_observation = trace_client.observations[2]
    assert retrieval_observation["options"]["input"]["query"] == agent_payload()[
        "query"
    ]
    assert "results" in retrieval_observation["updates"][0]["output"]


def test_agent_stops_after_one_retry_if_evidence_is_still_insufficient(
    client, monkeypatch
):
    service = FakeCompletionService(
        answers=[INSUFFICIENT_EVIDENCE, INSUFFICIENT_EVIDENCE]
    )
    requests = install_agent_fakes(monkeypatch, service)

    response = client.post("/api/v1/rag/agent", json=agent_payload())

    assert response.status_code == 200
    assert response.json()["retry_used"] is True
    assert response.json()["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
    assert len(requests) == 2
    assert len(service.rewrite_inputs) == 1
    assert response.json()["llm_calls"] == 4


def test_agent_with_no_sources_skips_generation_and_retry(client, monkeypatch):
    service = CompletionService(api_key="")
    monkeypatch.setattr(routes, "completion_service", service)
    monkeypatch.setattr(
        routes,
        "retrieve",
        lambda _db, request: SearchResponse(
            query=request.query,
            mode=request.mode,
            total_candidates=0,
            results=[],
        ),
    )

    response = client.post("/api/v1/rag/agent", json=agent_payload())

    assert response.status_code == 200
    assert response.json()["retry_used"] is False
    assert response.json()["classification_fallback"] is False
    assert response.json()["llm_calls"] == 0
    assert response.json()["sources"] == []


@pytest.mark.parametrize(
    ("intent", "classification_error"),
    [
        ("maybe", None),
        ("general", RuntimeError("classifier unavailable")),
    ],
)
def test_agent_falls_back_to_hybrid_for_failed_or_invalid_classification(
    client, monkeypatch, intent, classification_error
):
    service = FakeCompletionService(
        intent=intent,
        classification_error=classification_error,
    )
    requests = install_agent_fakes(monkeypatch, service)

    response = client.post(
        "/api/v1/rag/agent",
        json=agent_payload("What is the latest critical incident?"),
    )

    assert response.status_code == 200
    assert response.json()["intent"] == "general"
    assert response.json()["classification_fallback"] is True
    assert response.json()["mode"] == "hybrid"
    assert requests[0].mode == "hybrid"
    assert response.json()["llm_calls"] == 2


def test_agent_returns_502_for_empty_rewrite(
    client, monkeypatch
):
    empty_rewrite = FakeCompletionService(
        answers=[INSUFFICIENT_EVIDENCE],
        rewritten_query="   ",
    )
    requests = install_agent_fakes(monkeypatch, empty_rewrite)
    empty_response = client.post(
        "/api/v1/rag/agent",
        json=agent_payload("What happened?"),
    )
    assert empty_response.status_code == 502
    assert len(requests) == 1


def test_public_agent_counts_each_llm_call_against_daily_budget(
    public_client, monkeypatch
):
    service = FakeCompletionService()
    requests = install_agent_fakes(monkeypatch, service)

    response = public_client.post(
        "/api/v1/rag/agent",
        json=agent_payload(),
    )

    assert response.status_code == 429
    assert response.json()["detail"] == "Global daily request limit exceeded"
    assert len(requests) == 1
    assert service.completed_queries == []
    with SessionLocal() as db:
        daily_count = db.execute(
            select(DailyRequestCounter.request_count)
        ).scalar_one()
        ip_count = db.execute(
            select(IpRateLimitCounter.request_count)
        ).scalar_one()
    assert daily_count == 1
    assert ip_count == 2


def test_public_agent_cache_hit_skips_retrieval_and_llm_calls(
    public_client, monkeypatch
):
    monkeypatch.setattr(settings, "PUBLIC_DAILY_REQUEST_LIMIT", 10)
    service = FakeCompletionService()
    requests = install_agent_fakes(monkeypatch, service)
    payload = agent_payload()

    first = public_client.post("/api/v1/rag/agent", json=payload)
    cached = public_client.post("/api/v1/rag/agent", json=payload)

    assert first.status_code == cached.status_code == 200
    assert first.json()["cache_hit"] is False
    assert cached.json()["cache_hit"] is True
    assert cached.json()["llm_calls"] == 0
    assert cached.headers["x-response-cache"] == "HIT"
    assert cached.headers["x-llm-calls"] == "0"
    assert len(requests) == 1
    assert service.completed_queries == [payload["query"]]
    with SessionLocal() as db:
        daily_count = db.execute(
            select(DailyRequestCounter.request_count)
        ).scalar_one()
    assert daily_count == 2


def test_public_agent_retry_reserves_every_llm_call_in_daily_budget(
    public_client, monkeypatch
):
    monkeypatch.setattr(settings, "PUBLIC_DAILY_REQUEST_LIMIT", 4)
    service = FakeCompletionService(
        answers=[INSUFFICIENT_EVIDENCE, "The documents were reviewed [1]."]
    )
    requests = install_agent_fakes(monkeypatch, service)

    response = public_client.post("/api/v1/rag/agent", json=agent_payload())

    assert response.status_code == 200
    assert response.json()["retry_used"] is True
    assert response.json()["llm_calls"] == 4
    assert len(requests) == 2
    with SessionLocal() as db:
        daily_count = db.execute(
            select(DailyRequestCounter.request_count)
        ).scalar_one()
        ip_count = db.execute(
            select(IpRateLimitCounter.request_count)
        ).scalar_one()
    assert daily_count == 4
    assert ip_count == 4


def test_failed_public_agent_request_is_not_cached(public_client, monkeypatch):
    monkeypatch.setattr(settings, "PUBLIC_DAILY_REQUEST_LIMIT", 2)
    service = FakeCompletionService(
        completion_error=RuntimeError("temporary model failure")
    )
    requests = install_agent_fakes(monkeypatch, service)
    payload = agent_payload()

    first = public_client.post("/api/v1/rag/agent", json=payload)
    second = public_client.post("/api/v1/rag/agent", json=payload)

    assert first.status_code == 502
    assert second.status_code == 429
    assert len(requests) == 1
    assert service.completed_queries == [payload["query"]]
    with SessionLocal() as db:
        cached_rows = db.execute(
            select(PublicResponseCache.cache_key)
        ).scalars().all()
        daily_count = db.execute(
            select(DailyRequestCounter.request_count)
        ).scalar_one()
    assert cached_rows == []
    assert daily_count == 2


def test_chat_exposes_latency_and_completion_call_count_headers(client, monkeypatch):
    request = SearchRequest(query="customs hold", mode="hybrid")
    monkeypatch.setattr(
        routes,
        "retrieve",
        lambda _db, search_request: search_response(search_request),
    )

    def generate(*, query, mode, search_response, before_llm_call):
        before_llm_call()
        return RagResponse(
            query=query,
            answer="The shipment was held [1].",
            mode=mode,
            sources=[],
        )

    monkeypatch.setattr(routes, "generate_rag_response", generate)
    response = client.post(
        "/api/v1/rag/chat",
        json={"query": request.query, "mode": request.mode},
    )

    assert response.status_code == 200
    assert response.headers["x-llm-calls"] == "1"
    assert float(response.headers["x-request-latency-ms"]) >= 0
    assert set(response.json()) == {"query", "answer", "mode", "sources"}
