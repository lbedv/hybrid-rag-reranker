import math
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.core.config import settings
from app.services.embedding import EmbeddingService


def test_embedding_exact_unit_norm():
    svc = EmbeddingService(api_key="")
    emb = svc.get_embedding("Test incident content for unit norm")
    assert len(emb) == 1536
    # Exact L2 norm must be 1.0
    norm_sq = sum(x * x for x in emb)
    assert math.isclose(norm_sq, 1.0, rel_tol=1e-7)


def test_embedding_api_key_whitespace_safety():
    # Whitespace-only keys must not instantiate client or set is_live = True
    svc_empty = EmbeddingService(api_key="")
    assert not svc_empty.is_live
    assert svc_empty.api_key is None

    svc_spaces = EmbeddingService(api_key="   ")
    assert not svc_spaces.is_live
    assert svc_spaces.api_key is None


def test_embedding_placeholder_api_key_is_offline():
    svc = EmbeddingService(api_key="your_openai_api_key_here")
    assert not svc.is_live
    assert svc.api_key is None


def test_embedding_service_logs_when_offline(caplog):
    with caplog.at_level(logging.WARNING, logger="app.services.embedding"):
        EmbeddingService(api_key="", model="offline-test-model")

    assert "using deterministic offline embeddings" in caplog.text
    assert "offline-test-model" in caplog.text


def test_embedding_client_uses_configured_base_url(monkeypatch):
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    monkeypatch.setattr(settings, "OPENAI_BASE_URL", base_url)

    with patch("app.services.embedding.OpenAI") as openai_client:
        EmbeddingService(api_key="test-key")

    openai_client.assert_called_once_with(api_key="test-key", base_url=base_url)


def test_embedding_client_uses_sdk_default_for_blank_base_url(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_BASE_URL", "  ")

    with patch("app.services.embedding.OpenAI") as openai_client:
        EmbeddingService(api_key="test-key")

    openai_client.assert_called_once_with(api_key="test-key", base_url=None)


def test_embedding_request_uses_configured_dimensions():
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.1] * 1536)]
    )
    service = EmbeddingService(
        api_key="test-key",
        model="text-embedding-004",
        dim=1536,
    )
    service._client = mock_client

    embeddings = service.get_embeddings(["incident"])

    assert len(embeddings[0]) == 1536
    mock_client.embeddings.create.assert_called_once_with(
        input=["incident"],
        model="text-embedding-004",
        dimensions=1536,
    )


def test_embedding_rejects_response_with_wrong_dimensions():
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.1] * 768)]
    )
    service = EmbeddingService(
        api_key="test-key",
        model="text-embedding-004",
        dim=1536,
    )
    service._client = mock_client

    with pytest.raises(ValueError, match="configured dimension is 1536"):
        service.get_embeddings(["incident"])


def test_embedding_deterministic():
    svc = EmbeddingService(api_key="")
    e1 = svc.get_embedding("customs clearance failure")
    e2 = svc.get_embedding("customs clearance failure")
    assert e1 == e2
