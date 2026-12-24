from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import delete, select
from starlette.requests import Request

from app.api import routes
from app.core.config import settings
from app.db.models import (
    DailyRequestCounter,
    IpRateLimitCounter,
    PublicResponseCache,
)
from app.db.session import SessionLocal
from app.main import app
from app.schemas.rag import RagResponse
from app.schemas.search import SearchResponse
from app.services.public_api import resolve_client_ip


@pytest.fixture
def public_client(monkeypatch):
    monkeypatch.setattr(settings, "PUBLIC_MODE", True)
    monkeypatch.setattr(settings, "PUBLIC_IP_WINDOW_SECONDS", 3600)
    monkeypatch.setattr(settings, "CLIENT_IP_SOURCE", "peer")
    with TestClient(app, client=("192.0.2.10", 50000)) as test_client:
        with SessionLocal() as db:
            db.execute(delete(PublicResponseCache))
            db.execute(delete(IpRateLimitCounter))
            db.execute(delete(DailyRequestCounter))
            db.commit()
        yield test_client


def empty_search_response() -> SearchResponse:
    return SearchResponse(
        query="sample query",
        mode="sparse",
        total_candidates=0,
        results=[],
    )


def test_public_mode_disables_document_ingestion(public_client):
    response = public_client.post("/api/v1/documents/ingest", json=[])

    assert response.status_code == 404
    assert response.json()["detail"] == "Document ingestion is disabled in public mode"


def test_public_api_rejects_long_queries_and_top_k_over_ten(public_client):
    long_query = public_client.post(
        "/api/v1/search",
        json={"query": "x" * 501, "mode": "sparse"},
    )
    large_top_k = public_client.post(
        "/api/v1/search",
        json={"query": "customs", "top_k": 11, "mode": "sparse"},
    )

    assert long_query.status_code == 422
    assert large_top_k.status_code == 422


def test_public_api_accepts_a_500_character_query(public_client):
    with patch.object(
        routes,
        "retrieve",
        return_value=empty_search_response(),
    ):
        response = public_client.post(
            "/api/v1/search",
            json={"query": "x" * 500, "mode": "sparse"},
        )

    assert response.status_code == 200


def test_public_search_caches_results_but_counts_cache_hits_per_ip(public_client):
    with patch.object(
        routes,
        "retrieve",
        return_value=empty_search_response(),
    ) as retrieve:
        responses = [
            public_client.post(
                "/api/v1/search",
                json={"query": "same query", "mode": "sparse"},
            )
            for _ in range(6)
        ]

    assert [response.status_code for response in responses] == [
        200,
        200,
        200,
        200,
        200,
        429,
    ]
    retrieve.assert_called_once()
    with SessionLocal() as db:
        daily_count = db.execute(
            select(DailyRequestCounter.request_count)
        ).scalar_one()
        ip_count = db.execute(
            select(IpRateLimitCounter.request_count)
        ).scalar_one()
        expiration = db.execute(
            select(PublicResponseCache.expires_at)
        ).scalar_one()

    assert daily_count == 1
    assert ip_count == 5
    assert expiration > datetime.now(timezone.utc)


def test_public_daily_limit_counts_only_cache_misses(public_client, monkeypatch):
    monkeypatch.setattr(settings, "PUBLIC_DAILY_REQUEST_LIMIT", 1)
    with patch.object(
        routes,
        "retrieve",
        return_value=empty_search_response(),
    ) as retrieve:
        first = public_client.post(
            "/api/v1/search",
            json={"query": "first query", "mode": "sparse"},
        )
        second = public_client.post(
            "/api/v1/search",
            json={"query": "different query", "mode": "sparse"},
        )

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["detail"] == "Global daily request limit exceeded"
    retrieve.assert_called_once()
    with SessionLocal() as db:
        daily_count = db.execute(
            select(DailyRequestCounter.request_count)
        ).scalar_one()
    assert daily_count == 1


def test_public_rag_chat_caches_answer_and_counts_one_daily_request(public_client):
    rag_response = RagResponse(
        query="same question",
        answer="No matching incident was found.",
        mode="sparse",
        sources=[],
    )
    payload = {"query": "same question", "mode": "sparse"}
    with patch.object(
        routes,
        "retrieve",
        return_value=empty_search_response(),
    ) as retrieve, patch.object(
        routes,
        "generate_rag_response",
        return_value=rag_response,
    ) as generate:
        first = public_client.post("/api/v1/rag/chat", json=payload)
        second = public_client.post("/api/v1/rag/chat", json=payload)

    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    retrieve.assert_called_once()
    generate.assert_called_once()
    with SessionLocal() as db:
        daily_count = db.execute(
            select(DailyRequestCounter.request_count)
        ).scalar_one()
    assert daily_count == 1


@pytest.mark.parametrize(
    ("forwarded_for", "expected"),
    [
        ("192.0.2.200, 198.51.100.7", "198.51.100.7"),
        ("198.51.100.7", "198.51.100.7"),
        ("192.0.2.200, 198.51.100.7, 203.0.113.9", "203.0.113.9"),
    ],
)
def test_resolve_client_ip_uses_last_cloud_run_forwarded_address(
    monkeypatch, forwarded_for, expected
):
    monkeypatch.setattr(settings, "CLIENT_IP_SOURCE", "cloud_run_x_forwarded_for")
    request = Request(
        {
            "type": "http",
            "headers": [(b"x-forwarded-for", forwarded_for.encode("ascii"))],
            "client": ("10.0.0.1", 8080),
        }
    )

    assert resolve_client_ip(request) == expected


def test_resolve_client_ip_rejects_empty_cloud_run_forwarded_address(monkeypatch):
    monkeypatch.setattr(settings, "CLIENT_IP_SOURCE", "cloud_run_x_forwarded_for")
    request = Request(
        {
            "type": "http",
            "headers": [(b"x-forwarded-for", b"198.51.100.7, ")],
            "client": ("10.0.0.1", 8080),
        }
    )

    with pytest.raises(HTTPException) as exc_info:
        resolve_client_ip(request)

    assert exc_info.value.status_code == 400


def test_render_client_ip_uses_cf_header_not_spoofed_forwarded_headers(monkeypatch):
    monkeypatch.setattr(settings, "CLIENT_IP_SOURCE", "render_cf_connecting_ip")
    request = Request(
        {
            "type": "http",
            "headers": [
                (b"cf-connecting-ip", b"198.51.100.23"),
                (b"x-forwarded-for", b"203.0.113.99, 203.0.113.44"),
            ],
            "client": ("10.0.0.2", 8080),
        }
    )

    assert resolve_client_ip(request) == "198.51.100.23"


@pytest.mark.parametrize(
    "cf_headers",
    [
        [],
        [b"not-an-ip"],
        [b"198.51.100.1, 203.0.113.2"],
        [b"198.51.100.1", b"203.0.113.2"],
    ],
)
def test_render_client_ip_falls_back_to_peer_for_missing_or_invalid_cf_header(
    monkeypatch, cf_headers
):
    monkeypatch.setattr(settings, "CLIENT_IP_SOURCE", "render_cf_connecting_ip")
    headers = [
        (b"x-forwarded-for", b"203.0.113.99, 198.51.100.23"),
        *((b"cf-connecting-ip", value) for value in cf_headers),
    ]
    request = Request(
        {
            "type": "http",
            "headers": headers,
            "client": ("192.0.2.44", 8080),
        }
    )

    assert resolve_client_ip(request) == "192.0.2.44"


def test_failed_search_is_not_cached_and_consumes_daily_limit(
    public_client, monkeypatch
):
    monkeypatch.setattr(settings, "PUBLIC_DAILY_REQUEST_LIMIT", 2)
    with patch.object(
        routes,
        "retrieve",
        side_effect=RuntimeError("temporary retrieval failure"),
    ) as retrieve:
        first = public_client.post(
            "/api/v1/search",
            json={"query": "same query", "mode": "sparse"},
        )
        second = public_client.post(
            "/api/v1/search",
            json={"query": "same query", "mode": "sparse"},
        )
        over_limit = public_client.post(
            "/api/v1/search",
            json={"query": "different query", "mode": "sparse"},
        )

    assert first.status_code == second.status_code == 502
    assert over_limit.status_code == 429
    assert over_limit.json()["detail"] == "Global daily request limit exceeded"
    assert retrieve.call_count == 2
    with SessionLocal() as db:
        daily_count = db.execute(
            select(DailyRequestCounter.request_count)
        ).scalar_one()
        cached_count = db.execute(
            select(PublicResponseCache.cache_key)
        ).scalars().all()
    assert daily_count == 2
    assert cached_count == []


def test_public_request_cleans_expired_cache_and_old_counter_rows(public_client):
    now = datetime.now(timezone.utc)
    with SessionLocal() as db:
        db.add(
            PublicResponseCache(
                cache_key="f" * 64,
                response={},
                expires_at=now - timedelta(seconds=1),
            )
        )
        db.add(
            IpRateLimitCounter(
                ip_hash="a" * 64,
                window_start=now - timedelta(days=2),
                request_count=1,
            )
        )
        db.add(
            DailyRequestCounter(
                usage_date=now.date() - timedelta(days=1),
                request_count=1,
            )
        )
        db.commit()

    with patch.object(
        routes,
        "retrieve",
        return_value=empty_search_response(),
    ):
        response = public_client.post(
            "/api/v1/search",
            json={"query": "cleanup query", "mode": "sparse"},
        )

    assert response.status_code == 200
    with SessionLocal() as db:
        expired_cache_rows = db.execute(
            select(PublicResponseCache.cache_key).where(
                PublicResponseCache.expires_at <= datetime.now(timezone.utc)
            )
        ).scalars().all()
        old_ip_rows = db.execute(
            select(IpRateLimitCounter.ip_hash).where(
                IpRateLimitCounter.window_start < now - timedelta(hours=1)
            )
        ).scalars().all()
        old_daily_rows = db.execute(
            select(DailyRequestCounter.usage_date).where(
                DailyRequestCounter.usage_date < now.date()
            )
        ).scalars().all()

    assert expired_cache_rows == []
    assert old_ip_rows == []
    assert old_daily_rows == []
