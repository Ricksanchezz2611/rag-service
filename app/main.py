import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from sqlalchemy import text

from app import models  # noqa: F401 - registers DocumentChunk on Base.metadata
from app.database import Base, engine
from app.routers import ingest, query

RUN_DB_INIT = os.getenv("RUN_DB_INIT", "true").lower() == "true"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if RUN_DB_INIT:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
            await conn.run_sync(Base.metadata.create_all)
    yield
    await engine.dispose()


app = FastAPI(
    title="Corrective RAG Service",
    version="1.0.0",
    description="FastAPI + pgvector (HNSW) + LangGraph Corrective RAG API",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.include_router(ingest.router)
app.include_router(query.router)


@app.get("/health")
async def health_check() -> dict[str, str]:
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return {"status": "ok"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database unreachable") from exc