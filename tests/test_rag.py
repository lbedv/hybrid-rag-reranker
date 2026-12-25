from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from app.core.config import settings
from app.schemas.search import SearchResultItem, SearchResponse
from app.services.rag import (
    INSUFFICIENT_EVIDENCE,
    INSUFFICIENT_EVIDENCE_MESSAGE,
    UNCITED_ANSWER,
    UNCITED_ANSWER_MESSAGE,
    CompletionService,
    generate_rag_response,
)


def make_search_response(result_count: int = 1) -> SearchResponse:
    return SearchResponse(
        query="customs semiconductor hold",
        mode="hybrid+rerank",
        total_candidates=result_count,
        results=[
            SearchResultItem(
                id=uuid4(),
                title=(
                    "Emergency customs inspection hold"
                    if result_count == 1
                    else f"Emergency customs inspection hold #{index}"
                ),
                content="A semiconductor shipment was held for customs documentation review.",
                category="customs",
                region="EU-West",
                severity_level=5,
                occurred_at=datetime(2026, 11, 18, tzinfo=timezone.utc),
                final_score=0.9,
            )
            for index in range(1, result_count + 1)
        ],
    )


def test_generate_rag_response_offline():
    search_response = make_search_response()

    result = generate_rag_response(
        query="What happened?",
        mode="hybrid+rerank",
        search_response=search_response,
        service=CompletionService(api_key=""),
    )

    assert "[1]" in result.answer
    assert result.sources[0].citation == 1
    assert result.sources[0].title == "Emergency customs inspection hold"


def test_generate_rag_response_without_retrieval_results():
    search_response = SearchResponse(
        query="missing incident",
        mode="hybrid+rerank",
        total_candidates=0,
        results=[],
    )

    result = generate_rag_response(
        query="What happened?",
        mode="hybrid+rerank",
        search_response=search_response,
        service=CompletionService(api_key=""),
    )

    assert "could not find" in result.answer
    assert result.sources == []


def test_completion_service_uses_mocked_openai_client():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="The shipment was held for documentation review [1]."
                )
            )
        ]
    )

    service = CompletionService(api_key="test-key")
    service._client = mock_client

    calls = []
    answer = service.complete(
        "Why was the shipment held?",
        make_search_response(),
        before_llm_call=lambda: calls.append("completion"),
    )

    assert "[1]" in answer
    assert calls == ["completion"]
    mock_client.chat.completions.create.assert_called_once()
    call = mock_client.chat.completions.create.call_args
    assert call.kwargs["temperature"] == 0
    assert call.kwargs["max_tokens"] == 500
    prompt = call.kwargs["messages"][1]["content"]
    assert "[1]" in prompt
    assert "Severity: 5" in prompt
    assert "Occurred at: 2026-11-18T00:00:00+00:00" in prompt


def test_completion_client_uses_configured_base_url(monkeypatch):
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    monkeypatch.setattr(settings, "OPENAI_BASE_URL", base_url)

    with patch("app.services.rag.OpenAI") as openai_client:
        CompletionService(api_key="test-key")

    openai_client.assert_called_once_with(api_key="test-key", base_url=base_url)


def test_completion_client_uses_sdk_default_for_blank_base_url(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_BASE_URL", "  ")

    with patch("app.services.rag.OpenAI") as openai_client:
        CompletionService(api_key="test-key")

    openai_client.assert_called_once_with(api_key="test-key", base_url=None)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What is the latest critical customs incident?", "recency_severity"),
        ("Why was the shipment delayed?", "general"),
    ],
)
def test_offline_agent_intent_classification(query, expected):
    service = CompletionService(api_key="")

    assert service.classify_intent(query) == expected


def test_live_agent_intent_classification_counts_and_validates_llm_call():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="recency_severity")
            )
        ]
    )
    service = CompletionService(api_key="test-key")
    service._client = mock_client
    calls = []

    intent = service.classify_intent(
        "What is the latest critical incident?",
        before_llm_call=lambda: calls.append("classify"),
    )

    assert intent == "recency_severity"
    assert calls == ["classify"]
    assert mock_client.chat.completions.create.call_args.kwargs["max_tokens"] == 10


def test_live_agent_rewrites_query_and_counts_llm_call():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="customs semiconductor hold")
            )
        ]
    )
    service = CompletionService(api_key="test-key")
    service._client = mock_client
    calls = []

    rewritten = service.rewrite_query(
        "Why was the chip delayed?",
        "Why was the chip delayed?",
        before_llm_call=lambda: calls.append("rewrite"),
    )

    assert rewritten == "customs semiconductor hold"
    assert calls == ["rewrite"]
    prompt = mock_client.chat.completions.create.call_args.kwargs["messages"][1][
        "content"
    ]
    assert "Why was the chip delayed?" in prompt


def test_offline_agent_rewrite_respects_search_query_length_limit():
    service = CompletionService(api_key="")
    long_query = "x" * 500

    rewritten = service.rewrite_query(long_query, long_query)

    assert rewritten
    assert len(rewritten) <= 500


def test_live_agent_rejects_unrecognized_intent():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="maybe"))]
    )
    service = CompletionService(api_key="test-key")
    service._client = mock_client

    with pytest.raises(RuntimeError, match="invalid intent"):
        service.classify_intent("What happened?")


def test_completion_service_rejects_empty_llm_response():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="   "))]
    )

    service = CompletionService(api_key="test-key")
    service._client = mock_client

    with pytest.raises(RuntimeError, match="empty response"):
        service.complete("Why was the shipment held?", make_search_response())


def test_completion_service_rejects_invalid_citation():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="The shipment was held [99].")
            )
        ]
    )

    service = CompletionService(api_key="test-key")
    service._client = mock_client

    with pytest.raises(RuntimeError, match="invalid source citations"):
        service.complete("Why was the shipment held?", make_search_response())


def test_completion_service_accepts_comma_separated_citation_list():
    answer = (
        "The collision was caused by a LiDAR sensor blind spot "
        "[1, 2, 3, 4, 5]."
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=answer))
        ]
    )
    service = CompletionService(api_key="test-key")
    service._client = mock_client

    result = service.complete(
        "What caused the collision?",
        make_search_response(result_count=5),
    )

    assert result == answer


def test_completion_service_abstains_on_answer_without_citations():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="The shipment was held.")
            )
        ]
    )

    service = CompletionService(api_key="test-key")
    service._client = mock_client

    answer = service.complete("Why was the shipment held?", make_search_response())

    assert answer == UNCITED_ANSWER


def test_generate_rag_response_returns_clear_message_for_uncited_answer():
    service = MagicMock()
    service.complete.return_value = UNCITED_ANSWER

    result = generate_rag_response(
        query="Why was the shipment held?",
        mode="hybrid+rerank",
        search_response=make_search_response(),
        service=service,
    )

    assert result.answer == UNCITED_ANSWER_MESSAGE
    assert len(result.sources) == 1


def test_rag_chat_endpoint_returns_200_for_uncited_answer():
    from fastapi.testclient import TestClient
    from app.main import app
    from app.api import routes

    with patch.object(routes, "retrieve", return_value=make_search_response()), patch(
        "app.services.rag.completion_service.complete",
        return_value=UNCITED_ANSWER,
    ):
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/rag/chat",
                json={
                    "query": "What caused the collision?",
                    "top_k": 5,
                    "mode": "hybrid+rerank",
                },
            )

    assert response.status_code == 200
    assert response.json()["answer"] == UNCITED_ANSWER_MESSAGE
    assert len(response.json()["sources"]) == 1


def test_completion_service_accepts_exact_insufficient_evidence_response():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=f" {INSUFFICIENT_EVIDENCE}\n")
            )
        ]
    )

    service = CompletionService(api_key="test-key")
    service._client = mock_client

    answer = service.complete("What caused the delay?", make_search_response())

    assert answer == INSUFFICIENT_EVIDENCE
    prompt = mock_client.chat.completions.create.call_args.kwargs["messages"][1][
        "content"
    ]
    assert f"reply exactly {INSUFFICIENT_EVIDENCE}" in prompt


def test_generate_rag_response_returns_readable_insufficient_evidence_message():
    service = MagicMock()
    service.complete.return_value = INSUFFICIENT_EVIDENCE
    result = generate_rag_response(
        query="What caused the delay?",
        mode="hybrid+rerank",
        search_response=make_search_response(),
        service=service,
    )

    assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert "[" not in result.answer


def test_rag_chat_endpoint_with_mocked_retrieval_and_completion():
    from fastapi.testclient import TestClient
    from app.main import app
    from app.api import routes

    search_response = make_search_response()
    with patch.object(routes, "retrieve", return_value=search_response), patch(
        "app.api.routes.generate_rag_response",
        wraps=generate_rag_response,
    ), patch(
        "app.services.rag.completion_service.complete",
        return_value="The shipment was held for review [1].",
    ):
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/rag/chat",
                json={
                    "query": "Why was the shipment held?",
                    "top_k": 5,
                    "mode": "hybrid+rerank",
                },
            )

    assert response.status_code == 200
    data = response.json()
    assert "[1]" in data["answer"]
    assert data["sources"][0]["citation"] == 1


def test_rag_chat_endpoint_returns_200_for_insufficient_evidence():
    from fastapi.testclient import TestClient
    from app.main import app
    from app.api import routes

    with patch.object(routes, "retrieve", return_value=make_search_response()), patch(
        "app.services.rag.completion_service.complete",
        return_value=INSUFFICIENT_EVIDENCE,
    ):
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/rag/chat",
                json={
                    "query": "What caused the delay?",
                    "top_k": 5,
                    "mode": "hybrid+rerank",
                },
            )

    assert response.status_code == 200
    assert response.json()["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
    assert "[" not in response.json()["answer"]


def test_rag_chat_endpoint_does_not_expose_upstream_error():
    from fastapi.testclient import TestClient
    from app.main import app
    from app.api import routes

    with patch.object(
        routes,
        "retrieve",
        side_effect=RuntimeError("upstream details must remain private"),
    ):
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/rag/chat",
                json={"query": "test", "mode": "hybrid"},
            )

    assert response.status_code == 502
    assert response.json()["detail"] == "RAG generation failed"
    assert "upstream details" not in response.text
