from datetime import datetime

from pydantic import BaseModel

from app.schemas.search import SearchRequest, SearchMode


class RagRequest(SearchRequest):
    pass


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
