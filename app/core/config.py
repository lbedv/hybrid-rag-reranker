from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DATABASE_URL: str = "postgresql+psycopg://postgres:postgres@localhost:5432/hybrid_rag"
    OPENAI_API_KEY: str | None = None
    OPENAI_BASE_URL: str | None = None
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIM: int = 1536
    COMPLETION_MODEL: str = "gpt-4o-mini"
    LANGFUSE_PUBLIC_KEY: str | None = None
    LANGFUSE_SECRET_KEY: str | None = None
    LANGFUSE_BASE_URL: str | None = None

    # Public demo protections
    PUBLIC_MODE: bool = True
    PUBLIC_IP_REQUEST_LIMIT: int = Field(default=5, gt=0)
    PUBLIC_IP_WINDOW_SECONDS: int = Field(default=60, gt=0)
    PUBLIC_DAILY_REQUEST_LIMIT: int = Field(default=100, gt=0)
    PUBLIC_RESPONSE_CACHE_TTL_SECONDS: int = Field(default=86400, gt=0)
    CLIENT_IP_SOURCE: Literal[
        "peer",
        "render_cf_connecting_ip",
        "cloud_run_x_forwarded_for",
    ] = "peer"

    # Default retrieval & reranking parameters
    DEFAULT_RRF_K: int = 60
    DEFAULT_HALF_LIFE_DAYS: float = 30.0

    # Default weights: (V, T, C, S)
    WEIGHT_V: float = 0.70
    WEIGHT_T: float = 0.15
    WEIGHT_C: float = 0.10
    WEIGHT_S: float = 0.05


settings = Settings()
