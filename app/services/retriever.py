from typing import Any
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Incident
from app.schemas.search import SearchRequest, SearchResponse, SearchResultItem
from app.services.embedding import embedding_service
from app.services.fusion import reciprocal_rank_fusion
from app.services.reranker import RerankerWeights, rerank


def dense_retrieval(
    db: Session,
    query_vector: list[float],
    limit: int = 30,
    region: str | None = None,
) -> list[dict[str, Any]]:
    """
    Dense retrieval using pgvector cosine distance.
    Returns up to `limit` candidates sorted by cosine distance ascending.
    """
    distance_col = Incident.embedding.cosine_distance(query_vector).label("distance")
    stmt = (
        select(
            Incident.id,
            Incident.title,
            Incident.content,
            Incident.category,
            Incident.region,
            Incident.severity_level,
            Incident.occurred_at,
            distance_col,
        )
        .order_by(distance_col.asc())
        .limit(limit)
    )
    if region:
        stmt = stmt.where(func.lower(Incident.region) == region.strip().lower())
    rows = db.execute(stmt).all()

    candidates: list[dict[str, Any]] = []
    for rank, row in enumerate(rows, start=1):
        # Convert distance to cosine similarity score in [0, 1]
        dist = float(row.distance)
        sim_score = max(0.0, 1.0 - (dist / 2.0))  # cosine distance <=> in [0, 2]
        candidates.append(
            {
                "id": row.id,
                "title": row.title,
                "content": row.content,
                "category": row.category,
                "region": row.region,
                "severity_level": row.severity_level,
                "occurred_at": row.occurred_at,
                "dense_rank": rank,
                "sparse_rank": None,
                "dense_score": round(sim_score, 4),
                "sparse_score": None,
                "score": sim_score,
            }
        )
    return candidates


def sparse_retrieval(
    db: Session,
    query_text: str,
    limit: int = 30,
    region: str | None = None,
) -> list[dict[str, Any]]:
    """
    Sparse retrieval using PostgreSQL Full-Text Search (tsvector).
    Falls back to any query term only when the strict query has no matches.
    """

    def search(tsquery: Any) -> list[Any]:
        rank_col = func.ts_rank_cd(
            Incident.search_vector, tsquery
        ).label("sparse_score")
        stmt = (
            select(
                Incident.id,
                Incident.title,
                Incident.content,
                Incident.category,
                Incident.region,
                Incident.severity_level,
                Incident.occurred_at,
                rank_col,
            )
            .where(Incident.search_vector.op("@@")(tsquery))
            .order_by(rank_col.desc())
            .limit(limit)
        )
        if region:
            stmt = stmt.where(
                func.lower(Incident.region) == region.strip().lower()
            )
        return db.execute(stmt).all()

    rows = search(func.websearch_to_tsquery("english", query_text))
    if not rows:
        query_vector = func.to_tsvector("english", query_text)
        query_terms = func.array_to_string(
            func.tsvector_to_array(query_vector),
            " | ",
        )
        rows = search(func.to_tsquery("english", query_terms))

    candidates: list[dict[str, Any]] = []
    for rank, row in enumerate(rows, start=1):
        raw_score = float(row.sparse_score)
        candidates.append(
            {
                "id": row.id,
                "title": row.title,
                "content": row.content,
                "category": row.category,
                "region": row.region,
                "severity_level": row.severity_level,
                "occurred_at": row.occurred_at,
                "dense_rank": None,
                "sparse_rank": rank,
                "dense_score": None,
                "sparse_score": round(raw_score, 4),
                "score": raw_score,
            }
        )
    return candidates


def retrieve(
    db: Session,
    request: SearchRequest,
    *,
    query_embedding: list[float] | None = None,
) -> SearchResponse:
    """
    Multi-mode retrieval pipeline:
    - 'vector': pgvector dense search only
    - 'sparse': PostgreSQL full-text search only
    - 'hybrid': dense + sparse fused via RRF
    - 'hybrid+rerank': hybrid fused via RRF + Metadata Reranker
    """
    # 1. Compute query vector
    query_vec = None
    if request.mode != "sparse":
        query_vec = (
            query_embedding
            if query_embedding is not None
            else embedding_service.get_embedding(request.query)
        )

    # 2. Execute retrieval based on selected mode
    pool_limit = max(30, request.top_k)

    if request.mode == "sparse":
        sparse_candidates = sparse_retrieval(
            db,
            request.query,
            limit=pool_limit,
            region=request.region,
        )
        total_candidates = len(sparse_candidates)
        for doc in sparse_candidates:
            doc["rank_before"] = doc["sparse_rank"]
            doc["rank_after"] = doc["sparse_rank"]
            doc["rank_delta"] = 0
            doc["final_score"] = doc["sparse_score"]
        final_list = sparse_candidates[: request.top_k]

    elif request.mode == "vector":
        assert query_vec is not None
        dense_candidates = dense_retrieval(
            db,
            query_vec,
            limit=pool_limit,
            region=request.region,
        )
        total_candidates = len(dense_candidates)
        # In vector mode, rank_before and rank_after match dense_rank
        for doc in dense_candidates:
            doc["rank_before"] = doc["dense_rank"]
            doc["rank_after"] = doc["dense_rank"]
            doc["rank_delta"] = 0
            doc["final_score"] = doc["dense_score"]
        final_list = dense_candidates[: request.top_k]

    elif request.mode == "hybrid":
        assert query_vec is not None
        dense_candidates = dense_retrieval(
            db,
            query_vec,
            limit=pool_limit,
            region=request.region,
        )
        sparse_candidates = sparse_retrieval(
            db,
            request.query,
            limit=pool_limit,
            region=request.region,
        )
        fused = reciprocal_rank_fusion(
            dense_candidates,
            sparse_candidates,
            k=settings.DEFAULT_RRF_K,
        )
        total_candidates = len(fused)
        for doc in fused:
            doc["rank_after"] = doc["rank_before"]
            doc["rank_delta"] = 0
            doc["final_score"] = round(doc["rrf_score"], 6)
        final_list = fused[: request.top_k]

    else:  # hybrid+rerank
        assert query_vec is not None
        dense_candidates = dense_retrieval(
            db,
            query_vec,
            limit=pool_limit,
            region=request.region,
        )
        sparse_candidates = sparse_retrieval(
            db,
            request.query,
            limit=pool_limit,
            region=request.region,
        )
        fused = reciprocal_rank_fusion(
            dense_candidates,
            sparse_candidates,
            k=settings.DEFAULT_RRF_K,
        )
        total_candidates = len(fused)

        # Build custom or default weights
        if request.weights:
            rerank_weights = RerankerWeights(
                weight_v=request.weights.weight_v,
                weight_t=request.weights.weight_t,
                weight_c=request.weights.weight_c,
                weight_s=request.weights.weight_s,
            )
        else:
            rerank_weights = RerankerWeights(
                weight_v=settings.WEIGHT_V,
                weight_t=settings.WEIGHT_T,
                weight_c=settings.WEIGHT_C,
                weight_s=settings.WEIGHT_S,
            )

        half_life = (
            request.half_life_days
            if request.half_life_days is not None
            else settings.DEFAULT_HALF_LIFE_DAYS
        )
        reranked = rerank(
            fused,
            query_category=request.category,
            weights=rerank_weights,
            now=request.now,
            half_life_days=half_life,
        )
        final_list = reranked[: request.top_k]

    # 3. Format response items
    items = [SearchResultItem.model_validate(doc) for doc in final_list]

    return SearchResponse(
        query=request.query,
        mode=request.mode,
        total_candidates=total_candidates,
        results=items,
    )
