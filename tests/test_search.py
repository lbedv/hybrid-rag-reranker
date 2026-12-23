from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.retriever import sparse_retrieval

REF_NOW = datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def sample_incidents(client):
    """Ensure search integration tests have a known sample dataset."""
    data_path = Path("data/sample_incidents.json")
    with data_path.open() as file:
        incidents = json.load(file)
    response = client.post("/api/v1/documents/ingest", json=incidents)
    assert response.status_code == 201
    yield


def test_search_vector_mode(client):
    """Test vector-only retrieval mode."""
    payload = {
        "query": "airport blizzard cargo grounded Chicago",
        "top_k": 3,
        "mode": "vector",
    }
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["mode"] == "vector"
    assert len(data["results"]) == 3
    first = data["results"][0]
    assert first["dense_rank"] == 1
    assert first["dense_score"] is not None
    assert first["final_score"] is not None
    assert first["rank_delta"] == 0


def test_search_hybrid_sparse_keyword_match(client):
    """Test hybrid retrieval finding an exact error code via sparse FTS."""
    payload = {
        "query": "ERR-PORT-ROTTERDAM-882",
        "top_k": 5,
        "mode": "hybrid",
    }
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["mode"] == "hybrid"
    assert len(data["results"]) > 0

    # The exact error code document must be in the results and have a sparse rank
    top_doc = data["results"][0]
    assert "ERR-PORT-ROTTERDAM-882" in top_doc["title"] or "ERR-PORT-ROTTERDAM-882" in top_doc["content"]
    assert top_doc["sparse_rank"] == 1
    assert top_doc["rrf_score"] is not None


def test_search_sparse_mode_uses_full_text_without_embedding(client):
    with patch(
        "app.services.retriever.embedding_service.get_embedding",
        side_effect=AssertionError("sparse mode must not request an embedding"),
    ) as get_embedding:
        response = client.post(
            "/api/v1/search",
            json={
                "query": "ERR-PORT-ROTTERDAM-882",
                "top_k": 5,
                "mode": "sparse",
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "sparse"
    assert data["results"]
    first = data["results"][0]
    assert "ERR-PORT-ROTTERDAM-882" in first["title"] or "ERR-PORT-ROTTERDAM-882" in first["content"]
    assert first["dense_rank"] is None
    assert first["sparse_rank"] == 1
    assert first["final_score"] is not None
    get_embedding.assert_not_called()


def test_search_sparse_falls_back_to_any_query_term(client):
    response = client.post(
        "/api/v1/search",
        json={
            "query": "ERR-PORT-ROTTERDAM-882 nonexistentterm",
            "top_k": 50,
            "mode": "sparse",
        },
    )

    assert response.status_code == 200
    results = response.json()["results"]
    assert any(
        item["id"] == "9470ae23-cd48-5ea8-89d7-72d9842cda6e"
        for item in results
    )


def test_search_sparse_returns_no_results_when_no_terms_match(client):
    response = client.post(
        "/api/v1/search",
        json={
            "query": "unmatchedtokenanother unmatchedtoken",
            "top_k": 5,
            "mode": "sparse",
        },
    )

    assert response.status_code == 200
    assert response.json()["results"] == []


def test_search_hybrid_rerank_breakdown_and_factors(client):
    """Test full hybrid+rerank pipeline returns factor breakdown and rank movements."""
    payload = {
        "query": "customs clearance inspection hold for semiconductors",
        "top_k": 5,
        "mode": "hybrid+rerank",
        "category": "customs",
        "now": REF_NOW.isoformat(),
    }
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["mode"] == "hybrid+rerank"
    assert len(data["results"]) > 0

    first = data["results"][0]
    assert "factors" in first and first["factors"] is not None
    assert "v" in first["factors"]
    assert "t" in first["factors"]
    assert "c" in first["factors"]
    assert "s" in first["factors"]
    assert "active_weights" in first and first["active_weights"] is not None
    assert first["rank_before"] is not None
    assert first["rank_after"] is not None
    assert first["rank_delta"] is not None


def test_search_recency_and_severity_trap(client):
    """
    Test recency and severity trap:
    Incident 1 is fresh (-2d, sev 5) vs Incident 2 which is old (-165d, sev 2).
    In hybrid+rerank, the fresh high-severity incident must beat the old low-severity one.
    """
    payload = {
        "query": "Rotterdam semiconductor customs",
        "top_k": 5,
        "mode": "hybrid+rerank",
        "category": "customs",
        "now": REF_NOW.isoformat(),
    }
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()

    results = data["results"]
    titles = [r["title"] for r in results]

    # Find the emergency Rotterdam semiconductor incident
    fresh_idx = next(
        (i for i, t in enumerate(titles) if "Emergency customs inspection hold" in t),
        None,
    )
    routine_idx = next(
        (i for i, t in enumerate(titles) if "Routine customs documentation verification" in t),
        None,
    )

    assert fresh_idx is not None
    assert routine_idx is not None
    # Fresh high-severity incident must rank higher (lower index) than routine old incident
    assert fresh_idx < routine_idx
    fresh_doc = results[fresh_idx]
    assert fresh_doc["factors"]["t"] > 0.9  # 2 days old -> very high T
    assert fresh_doc["factors"]["s"] == 1.0  # Severity 5 -> S = 1.0


def test_search_category_absent_weight_renormalization(client):
    """When category is omitted, active weight w_c is 0 and others re-normalize to 1.0."""
    payload = {
        "query": "damaged cold chain container",
        "top_k": 3,
        "mode": "hybrid+rerank",
        "category": None,
    }
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()
    first = data["results"][0]
    weights = first["active_weights"]
    assert weights["w_c"] == 0.0
    total_w = weights["w_v"] + weights["w_t"] + weights["w_s"]
    assert pytest.approx(total_w, abs=1e-3) == 1.0


def test_search_validation_errors(client):
    """Test validation errors for empty query, bad top_k, and invalid mode."""
    # Empty query
    r1 = client.post("/api/v1/search", json={"query": "", "mode": "hybrid"})
    assert r1.status_code == 422

    # Negative top_k
    r2 = client.post("/api/v1/search", json={"query": "test", "top_k": 0})
    assert r2.status_code == 422

    # Excessive top_k
    r3 = client.post("/api/v1/search", json={"query": "test", "top_k": 100})
    assert r3.status_code == 422

    # Invalid mode
    r4 = client.post("/api/v1/search", json={"query": "test", "mode": "invalid_mode"})
    assert r4.status_code == 422


def test_search_endpoint_logs_retrieval_failure(client, caplog):
    with patch(
        "app.api.routes.retrieve",
        side_effect=RuntimeError("private backend details"),
    ):
        response = client.post(
            "/api/v1/search",
            json={"query": "test", "mode": "hybrid"},
        )

    assert response.status_code == 502
    assert response.json()["detail"] == "Retrieval failed"
    assert "private backend details" not in response.text
    assert "Search request failed" in caplog.text


def test_search_hybrid_pool_limit_respects_top_k(client):
    """When top_k > 30 in hybrid mode, pool_limit expands so top_k results are returned."""
    payload = {
        "query": "delay",
        "top_k": 50,
        "mode": "hybrid",
    }
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert len(data["results"]) == 50


def test_search_half_life_zero_disables_decay(client):
    """Explicit half_life_days=0.0 must disable recency decay (T=1.0) rather than falling back to default."""
    payload = {
        "query": "Rotterdam semiconductor customs inspection",
        "top_k": 5,
        "mode": "hybrid+rerank",
        "half_life_days": 0.0,
        "now": REF_NOW.isoformat(),
    }
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert len(data["results"]) > 0
    for item in data["results"]:
        assert item["factors"]["t"] == 1.0


def test_search_region_filter(client):
    payload = {
        "query": "customs clearance",
        "top_k": 10,
        "mode": "hybrid",
        "region": "EU-West",
    }
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    results = res.json()["results"]
    assert results
    assert all(item["region"] == "EU-West" for item in results)


def test_sparse_retrieval_propagates_db_errors():
    """Database errors in sparse_retrieval must propagate instead of leaving an aborted transaction."""
    mock_db = MagicMock()
    mock_db.execute.side_effect = RuntimeError("db error")
    with pytest.raises(RuntimeError, match="db error"):
        sparse_retrieval(mock_db, "rotterdam")
