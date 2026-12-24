from datetime import datetime
from typing import Literal
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field

SearchMode = Literal["vector", "sparse", "hybrid", "hybrid+rerank"]


class RerankerWeightsSchema(BaseModel):
    weight_v: float = Field(default=0.50, ge=0.0, le=1.0, description="Dense/RRF score weight")
    weight_t: float = Field(default=0.25, ge=0.0, le=1.0, description="Recency decay weight")
    weight_c: float = Field(default=0.15, ge=0.0, le=1.0, description="Category match weight")
    weight_s: float = Field(default=0.10, ge=0.0, le=1.0, description="Severity boost weight")


class SearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Search query string",
    )
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results to return")
    mode: SearchMode = Field(
        default="hybrid+rerank",
        description="Search pipeline mode: 'vector', 'sparse', 'hybrid', or 'hybrid+rerank'",
    )
    category: str | None = Field(default=None, description="Optional target category to boost")
    region: str | None = Field(
        default=None,
        min_length=1,
        description="Optional exact geographic region filter",
    )
    weights: RerankerWeightsSchema | None = Field(
        default=None,
        description="Optional custom weights for metadata reranker",
    )
    half_life_days: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional custom half-life days for recency decay (0 disables decay)",
    )
    now: datetime | None = Field(
        default=None,
        description="Optional reference datetime for deterministic scoring (used in eval/tests)",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "customs clearance inspection hold for semiconductors",
                "top_k": 5,
                "mode": "hybrid+rerank",
                "category": "customs",
                "region": "EU-West",
            }
        }
    )


class SearchResultItem(BaseModel):
    id: UUID
    title: str
    content: str
    category: str
    region: str | None = None
    severity_level: int
    occurred_at: datetime

    # Raw search & rank metadata
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None

    # Ranking movements
    rank_before: int | None = None
    rank_after: int | None = None
    rank_delta: int | None = None

    # Metadata breakdown & composite score
    factors: dict[str, float] | None = None
    active_weights: dict[str, float] | None = None
    final_score: float | None = None

    model_config = ConfigDict(from_attributes=True)


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    total_candidates: int
    results: list[SearchResultItem]
