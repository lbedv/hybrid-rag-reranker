from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.search import RerankerWeightsSchema, SearchMode, SearchRequest


class RagRequest(SearchRequest):
    pass


class RagAgentRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=50)
    category: str | None = None
    region: str | None = Field(default=None, min_length=1)
    weights: RerankerWeightsSchema | None = None
    half_life_days: float | None = Field(default=None, ge=0.0)
    now: datetime | None = None


class RagSource(BaseModel):
    citation: int
    id: str
    title: str
    content: str
    category: str
    region: str | None = None
    severity_level: int
    occurred_at: datetime


class RagResponse(BaseModel):
    query: str
    answer: str
    mode: SearchMode
    sources: list[RagSource]


class RagAgentResponse(RagResponse):
    intent: Literal["general", "recency_severity"]
    classification_fallback: bool = False
    retry_used: bool
    llm_calls: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    cache_hit: bool = False
