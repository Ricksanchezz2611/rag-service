from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from app.database import Base, engine, AsyncSessionLocal
from app.routers import ingest, query
from sqlalchemy import text
from app import models #registers DocumentChunk on Base.metadata

@asynccontextmanager
async def lifespan(_app : FastAPI):
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        await conn.run_sync(Base.metadata.create_all)
    yield
    await engine.dispose()


app = FastAPI(title="Corrective RAG Service", lifespan=lifespan)
app.include_router(ingest.router)
app.include_router(query.router)

@app.get("/health")
async def health_check() -> dict[str, str]:
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return{
            "status" : "ok"
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database unreachable") from exc