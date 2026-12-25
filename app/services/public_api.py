import hashlib
import ipaddress
import json
from http import HTTPStatus
from datetime import datetime, timedelta, timezone
from typing import TypeVar

from fastapi import HTTPException, Request, status
from pydantic import BaseModel, ValidationError
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import DailyRequestCounter, IpRateLimitCounter, PublicResponseCache
from app.schemas.rag import RagAgentRequest
from app.schemas.search import SearchRequest
from app.services.embedding import embedding_service
from app.services.rag import completion_service

ResponseT = TypeVar("ResponseT", bound=BaseModel)


class PublicProtectionUnavailable(RuntimeError):
    """Raised when PostgreSQL-backed public API protections cannot run."""


def resolve_client_ip(request: Request) -> str:
    if settings.CLIENT_IP_SOURCE == "render_cf_connecting_ip":
        cf_connecting_ips = request.headers.getlist("cf-connecting-ip")
        if len(cf_connecting_ips) != 1:
            return _direct_peer_ip(request)
        candidate = cf_connecting_ips[0].strip()
        try:
            return ipaddress.ip_address(candidate).compressed
        except ValueError:
            return _direct_peer_ip(request)

    if settings.CLIENT_IP_SOURCE == "cloud_run_x_forwarded_for":
        forwarded_for = request.headers.get("x-forwarded-for", "")
        forwarded_addresses = [address.strip() for address in forwarded_for.split(",")]
        if not forwarded_addresses or not forwarded_addresses[-1]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "Unable to determine client IP from the configured "
                    "Cloud Run proxy chain"
                ),
            )
        candidate = forwarded_addresses[-1]
    else:
        return _direct_peer_ip(request)

    try:
        return ipaddress.ip_address(candidate).compressed
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to determine client IP",
        ) from exc


def _direct_peer_ip(request: Request) -> str:
    candidate = request.client.host if request.client else ""
    try:
        return ipaddress.ip_address(candidate).compressed
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to determine client IP",
        ) from exc


def _cache_key(endpoint: str, payload: BaseModel) -> str:
    cache_context = {
        "endpoint": endpoint,
        "request": payload.model_dump(mode="json"),
        "embedding_model": embedding_service.model,
        "embedding_backend": "live" if embedding_service.is_live else "offline",
        "completion_model": completion_service.model,
        "completion_backend": "live" if completion_service.is_live else "offline",
        "rrf_k": settings.DEFAULT_RRF_K,
        "half_life_days": settings.DEFAULT_HALF_LIFE_DAYS,
        "weights": {
            "v": settings.WEIGHT_V,
            "t": settings.WEIGHT_T,
            "c": settings.WEIGHT_C,
            "s": settings.WEIGHT_S,
        },
    }
    serialized = json.dumps(cache_context, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _increment_ip_counter(db: Session, client_ip: str, now: datetime) -> None:
    width = settings.PUBLIC_IP_WINDOW_SECONDS
    bucket_timestamp = int(now.timestamp()) // width * width
    window_start = datetime.fromtimestamp(bucket_timestamp, tz=timezone.utc)
    ip_hash = hashlib.sha256(client_ip.encode("ascii")).hexdigest()
    statement = (
        pg_insert(IpRateLimitCounter)
        .values(
            ip_hash=ip_hash,
            window_start=window_start,
            request_count=1,
        )
        .on_conflict_do_update(
            index_elements=[
                IpRateLimitCounter.ip_hash,
                IpRateLimitCounter.window_start,
            ],
            set_={
                "request_count": IpRateLimitCounter.request_count + 1,
            },
            where=(
                IpRateLimitCounter.request_count
                < settings.PUBLIC_IP_REQUEST_LIMIT
            ),
        )
        .returning(IpRateLimitCounter.request_count)
    )
    try:
        count = db.execute(statement).scalar_one_or_none()
        db.execute(
            delete(IpRateLimitCounter).where(
                IpRateLimitCounter.window_start < window_start
            )
        )
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise PublicProtectionUnavailable(
            "Unable to update the per-IP request limit"
        ) from exc

    if count is None:
        window_end = window_start + timedelta(seconds=width)
        retry_after = max(1, int((window_end - now).total_seconds()))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Per-IP request limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )


def _get_cached_response(
    db: Session,
    cache_key: str,
    response_model: type[ResponseT],
    now: datetime,
) -> ResponseT | None:
    try:
        cached = db.execute(
            select(PublicResponseCache.response).where(
                PublicResponseCache.cache_key == cache_key,
                PublicResponseCache.expires_at > now,
            )
        ).scalar_one_or_none()
    except SQLAlchemyError as exc:
        db.rollback()
        raise PublicProtectionUnavailable(
            "Unable to read the public response cache"
        ) from exc

    if cached is None:
        return None
    try:
        return response_model.model_validate(cached)
    except ValidationError as exc:
        raise PublicProtectionUnavailable(
            "Cached public response does not match the API schema"
        ) from exc


def _increment_daily_counter(db: Session, now: datetime) -> None:
    usage_date = now.date()
    statement = (
        pg_insert(DailyRequestCounter)
        .values(usage_date=usage_date, request_count=1)
        .on_conflict_do_update(
            index_elements=[DailyRequestCounter.usage_date],
            set_={
                "request_count": DailyRequestCounter.request_count + 1,
            },
            where=(
                DailyRequestCounter.request_count
                < settings.PUBLIC_DAILY_REQUEST_LIMIT
            ),
        )
        .returning(DailyRequestCounter.request_count)
    )
    try:
        db.execute(
            delete(DailyRequestCounter).where(
                DailyRequestCounter.usage_date < usage_date
            )
        )
        count = db.execute(statement).scalar_one_or_none()
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise PublicProtectionUnavailable(
            "Unable to update the global daily request limit"
        ) from exc

    if count is None:
        tomorrow = datetime.combine(
            usage_date + timedelta(days=1),
            datetime.min.time(),
            tzinfo=timezone.utc,
        )
        retry_after = max(1, int((tomorrow - now).total_seconds()))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Global daily request limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )


def prepare_public_request(
    db: Session,
    request: Request,
    payload: SearchRequest | RagAgentRequest,
    endpoint: str,
    response_model: type[ResponseT],
) -> tuple[str | None, ResponseT | None]:
    if not settings.PUBLIC_MODE:
        return None, None
    if payload.top_k > 10:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail="top_k must be at most 10 in public mode",
        )

    now = datetime.now(timezone.utc)
    _increment_ip_counter(db, resolve_client_ip(request), now)
    cache_key = _cache_key(endpoint, payload)
    cached = _get_cached_response(db, cache_key, response_model, now)
    if cached is not None:
        return cache_key, cached

    _increment_daily_counter(db, now)
    return cache_key, None


def reserve_additional_llm_call(db: Session, request: Request) -> None:
    if not settings.PUBLIC_MODE:
        return
    now = datetime.now(timezone.utc)
    _increment_ip_counter(db, resolve_client_ip(request), now)
    _increment_daily_counter(db, now)


def cache_public_response(
    db: Session,
    cache_key: str | None,
    response: BaseModel,
) -> None:
    if cache_key is None:
        return

    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(
        seconds=settings.PUBLIC_RESPONSE_CACHE_TTL_SECONDS
    )
    response_json = response.model_dump(mode="json")
    statement = (
        pg_insert(PublicResponseCache)
        .values(
            cache_key=cache_key,
            response=response_json,
            expires_at=expires_at,
        )
        .on_conflict_do_update(
            index_elements=[PublicResponseCache.cache_key],
            set_={
                "response": response_json,
                "expires_at": expires_at,
            },
        )
    )
    try:
        db.execute(
            delete(PublicResponseCache).where(
                PublicResponseCache.expires_at <= now
            )
        )
        db.execute(statement)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise PublicProtectionUnavailable(
            "Unable to store the public response cache"
        ) from exc
