from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.core.config import settings
from app.schemas.search import SearchResponse, SearchResultItem
from app.services import embedding as embedding_service_module
from app.services import rag as rag_service
from app.services.tracing import TracingService


class RecordingObservation:
    def __init__(self):
        self.updates = []

    def update(self, **kwargs):
        self.updates.append(kwargs)


class RecordingLangfuse:
    def __init__(self):
        self.observations = []

    @contextmanager
    def start_as_current_observation(self, **options):
        observation = RecordingObservation()
        self.observations.append(
            {"options": options, "observation": observation}
        )
        yield observation


def make_search_response():
    return SearchResponse(
        query="customs delay",
        mode="hybrid",
        total_candidates=1,
        results=[
            SearchResultItem(
                id=uuid4(),
                title="Customs inspection hold",
                content="Documentation review delayed the shipment.",
                category="customs",
                region="EU-West",
                severity_level=3,
                occurred_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
                final_score=0.9,
            )
        ],
    )


def test_tracing_is_a_noop_without_langfuse_keys(monkeypatch):
    monkeypatch.setattr(settings, "LANGFUSE_PUBLIC_KEY", None)
    monkeypatch.setattr(settings, "LANGFUSE_SECRET_KEY", None)
    service = TracingService()

    with service.observation("rag-chat") as observation:
        observation.update(metadata={"cache_hit": False})

    assert service._client is None


@pytest.mark.parametrize(
    ("operation", "observation_name", "content"),
    [
        ("classify", "classify-intent", "general"),
        ("rewrite", "rewrite-query", "customs semiconductor delay"),
        ("complete", "generate-answer", "The shipment was delayed [1]."),
    ],
)
def test_live_llm_calls_record_provider_token_usage(
    monkeypatch, operation, observation_name, content
):
    recorder = RecordingLangfuse()
    tracer = TracingService()
    tracer._client = recorder
    monkeypatch.setattr(rag_service, "tracing", tracer)

    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: (
                    requests.append(kwargs)
                    or SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(content=content)
                            )
                        ],
                        usage=SimpleNamespace(
                            prompt_tokens=17,
                            completion_tokens=4,
                        ),
                    )
                )
            )
        )
    )
    requests = []
    completion = rag_service.CompletionService(
        api_key="test-key",
        model="test-model",
    )
    completion._client = mock_client

    if operation == "classify":
        assert completion.classify_intent("Why was the shipment delayed?") == "general"
    elif operation == "rewrite":
        assert completion.rewrite_query("Why was it delayed?", "delayed") == content
    else:
        assert completion.complete(
            "Why was the shipment delayed?",
            make_search_response(),
        ) == content

    assert len(recorder.observations) == 1
    recorded = recorder.observations[0]
    assert recorded["options"] == {
        "name": observation_name,
        "as_type": "generation",
        "model": "test-model",
        "input": requests[0]["messages"],
    }
    assert recorded["observation"].updates == [
        {"output": content},
        {"usage_details": {"input": 17, "output": 4}}
    ]


def test_live_embedding_call_records_provider_token_usage(monkeypatch):
    recorder = RecordingLangfuse()
    tracer = TracingService()
    tracer._client = recorder
    monkeypatch.setattr(embedding_service_module, "tracing", tracer)
    embedding = embedding_service_module.EmbeddingService(
        api_key="test-key",
        model="test-embedding-model",
        dim=3,
    )
    embedding._client = SimpleNamespace(
        embeddings=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])],
                usage=SimpleNamespace(prompt_tokens=8, total_tokens=8),
            )
        )
    )

    assert embedding.get_embedding("test input") == [0.1, 0.2, 0.3]

    recorded = recorder.observations[0]
    assert recorded["options"] == {
        "name": "create-embeddings",
        "as_type": "embedding",
        "model": "test-embedding-model",
        "input": ["test input"],
    }
    assert recorded["observation"].updates == [
        {"usage_details": {"input": 8}},
        {"output": {"embedding_count": 1, "dimensions": 3}},
    ]
