from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.routes import router as api_router
from app.db.session import init_db
from app.services.tracing import tracing


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize database extensions & schemas on startup
    init_db()
    try:
        yield
    finally:
        tracing.flush()


app = FastAPI(
    title="Hybrid Search & RAG Service",
    description="Dense (pgvector) + Sparse (FTS) + RRF + Metadata Reranker",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(api_router)


@app.get("/", include_in_schema=False)
def demo_page() -> FileResponse:
    return FileResponse(
        Path(__file__).parent / "static" / "demo.html",
        media_type="text/html",
    )
