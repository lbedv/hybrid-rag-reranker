import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import delete, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.sql import literal_column
from sqlalchemy.orm import Session
from uuid import UUID

from app.api.deps import get_db
from app.core.config import settings
from app.db.models import Incident, PublicResponseCache
from app.schemas.incident import IncidentCreate, IngestResponse
from app.schemas.rag import RagRequest, RagResponse
from app.schemas.search import SearchRequest, SearchResponse
from app.services.embedding import embedding_service
from app.services.public_api import (
    PublicProtectionUnavailable,
    cache_public_response,
    prepare_public_request,
)
from app.services.retriever import retrieve
from app.services.rag import generate_rag_response

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health")
def health_check(db: Session = Depends(get_db)):
    """Health check validating service availability, database connection, and pgvector extension."""
    try:
        # Check database connectivity
        db.execute(text("SELECT 1"))

        # Check pgvector extension
        vector_ext = db.execute(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        ).scalar()
        if not vector_ext:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="pgvector extension is not installed in database",
            )

        return {
            "status": "ok",
            "database": "connected",
            "pgvector": "installed",
        }
    except HTTPException:
        # Re-raise explicit HTTP exceptions without wrapping
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Health check failed",
        ) from exc


@router.post(
    "/api/v1/documents/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
)
def ingest_documents(
    documents: list[IncidentCreate],
    db: Session = Depends(get_db),
):
    """
    Idempotent document ingestion endpoint.
    Inserts incident documents with pgvector embeddings and FTS tsvector.
    Handles intra-batch duplicates and updates conflicts only when embedding provenance changes.
    """
    if settings.PUBLIC_MODE:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document ingestion is disabled in public mode",
        )
    if not documents:
        return IngestResponse(total=0, inserted=0, updated=0, skipped=0)

    # 1. Deduplicate within incoming batch to prevent PostgreSQL CardinalityViolation
    unique_documents: list[IncidentCreate] = []
    seen_ids: set[UUID] = set()
    for doc in documents:
        if doc.id in seen_ids:
            continue
        seen_ids.add(doc.id)
        unique_documents.append(doc)

    live_embeddings = embedding_service.is_live
    generated_embedding_model = (
        embedding_service.model if live_embeddings else "offline"
    )
    document_models = {
        doc.id: (
            "external"
            if doc.embedding is not None
            else generated_embedding_model
        )
        for doc in unique_documents
    }

    # 2. Skip rows already stored with the same embedding provenance.
    try:
        existing_models = dict(
            db.execute(
                select(Incident.id, Incident.embedding_model).where(
                    Incident.id.in_([doc.id for doc in unique_documents])
                )
            ).all()
        )
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Database lookup failed",
        ) from exc

    candidate_documents = [
        doc
        for doc in unique_documents
        if existing_models.get(doc.id) != document_models[doc.id]
    ]
    if not candidate_documents:
        return IngestResponse(
            total=len(documents),
            inserted=0,
            updated=0,
            skipped=len(documents),
        )

    # 3. Compute only embeddings needed for new or stale records.
    missing_indices = [
        i for i, doc in enumerate(candidate_documents) if doc.embedding is None
    ]
    if missing_indices:
        texts_to_embed = [
            f"{candidate_documents[i].title}\n{candidate_documents[i].content}"
            for i in missing_indices
        ]
        try:
            computed_embeddings = embedding_service.get_embeddings(texts_to_embed)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding generation failed",
            ) from exc

        for idx, emb in zip(missing_indices, computed_embeddings):
            candidate_documents[idx].embedding = emb

    # 4. Prepare records for bulk insert
    records = [
        {
            "id": doc.id,
            "title": doc.title,
            "content": doc.content,
            "category": doc.category,
            "region": doc.region,
            "severity_level": doc.severity_level,
            "occurred_at": doc.occurred_at,
            "embedding": doc.embedding,
            "embedding_model": document_models[doc.id],
        }
        for doc in candidate_documents
    ]

    # 5. Insert new rows or update rows when their embedding provenance changes.
    insert_stmt = pg_insert(Incident).values(records)
    excluded = insert_stmt.excluded
    insert_stmt = insert_stmt.on_conflict_do_update(
        index_elements=["id"],
        set_={
            "title": excluded.title,
            "content": excluded.content,
            "category": excluded.category,
            "region": excluded.region,
            "severity_level": excluded.severity_level,
            "occurred_at": excluded.occurred_at,
            "embedding": excluded.embedding,
            "embedding_model": excluded.embedding_model,
        },
        where=Incident.embedding_model != excluded.embedding_model,
    ).returning(Incident.id, literal_column("xmax = 0").label("inserted"))
    try:
        result = db.execute(insert_stmt)
        outcomes = result.all()
        if outcomes:
            db.execute(delete(PublicResponseCache))
        db.commit()
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Database insertion failed",
        ) from exc

    inserted_count = sum(outcome.inserted for outcome in outcomes)
    updated_count = len(outcomes) - inserted_count
    skipped_count = len(documents) - inserted_count - updated_count

    return IngestResponse(
        total=len(documents),
        inserted=inserted_count,
        updated=updated_count,
        skipped=skipped_count,
    )


@router.post(
    "/api/v1/search",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
)
def search_documents(
    request: SearchRequest,
    http_request: Request,
    db: Session = Depends(get_db),
):
    """
    Multi-mode retrieval endpoint:
    - mode='vector': Dense pgvector cosine search only.
    - mode='hybrid': Dense + Sparse (FTS) fused via RRF.
    - mode='hybrid+rerank': Full two-stage pipeline with Metadata Reranker.
    """
    try:
        cache_key, cached_response = prepare_public_request(
            db,
            http_request,
            request,
            "/api/v1/search",
            SearchResponse,
        )
        if cached_response is not None:
            return cached_response
        response = retrieve(db, request)
        cache_public_response(db, cache_key, response)
        return response
    except HTTPException:
        raise
    except PublicProtectionUnavailable as exc:
        logger.exception("Public search protection failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Public request protection unavailable",
        ) from exc
    except Exception as exc:
        logger.exception("Search request failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Retrieval failed",
        ) from exc


@router.post(
    "/api/v1/rag/chat",
    response_model=RagResponse,
    status_code=status.HTTP_200_OK,
)
def rag_chat(
    request: RagRequest,
    http_request: Request,
    db: Session = Depends(get_db),
):
    """Retrieve incidents, then synthesize a grounded answer with numbered citations."""
    try:
        cache_key, cached_response = prepare_public_request(
            db,
            http_request,
            request,
            "/api/v1/rag/chat",
            RagResponse,
        )
        if cached_response is not None:
            return cached_response
        search_request = SearchRequest.model_validate(request.model_dump())
        search_response = retrieve(db, search_request)
        response = generate_rag_response(
            query=request.query,
            mode=request.mode,
            search_response=search_response,
        )
        cache_public_response(db, cache_key, response)
        return response
    except HTTPException:
        raise
    except PublicProtectionUnavailable as exc:
        logger.exception("Public RAG protection failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Public request protection unavailable",
        ) from exc
    except Exception as exc:
        logger.exception("RAG request failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="RAG generation failed",
        ) from exc
