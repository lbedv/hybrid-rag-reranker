import pytest

from app.services.embedding import embedding_service
from app.services.rag import completion_service


@pytest.fixture(autouse=True)
def disable_live_api_clients(monkeypatch):
    monkeypatch.setattr(embedding_service, "_client", None)
    monkeypatch.setattr(completion_service, "_client", None)
