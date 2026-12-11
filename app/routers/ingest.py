from fastapi import APIRouter, Depends, HTTPException
from app.schemas import IngestResponse, IngestRequest
from app.database import get_db
from sqlalchemy.ext.asyncio import AsyncSession
from app.services.chunker import chunk_text
from app.services.embeddings import embed_texts
from app.repositories.chunk_repo import upsert_chunks
from sqlalchemy.exc import SQLAlchemyError

router = APIRouter(prefix="/ingest", tags = ["ingest"])
@router.post("", response_model = IngestResponse)
async def ingest_document(
    payload : IngestRequest,
    db : AsyncSession = Depends(get_db),
) -> IngestResponse :
    chunks = chunk_text(payload.content)
    if not chunks:
        raise HTTPException(status_code= 400, detail = "No non-empty chunks produced from content.")
    try:
        embeddings = embed_texts(chunks, task_type = "RETRIEVAL_DOCUMENT")
        if len(embeddings) != len(chunks) :
            raise HTTPException(
                status_code = 502,
                detail = "Embedding count mismatch with generated chunks."
            )
        #store the embeddings in postgres with db seesion [upsert_chunks is in repositories]
        stored_count = await upsert_chunks(
            db = db,
            source = payload.source,
            doc_type = payload.doc_type,
            chunks = chunks,
            embeddings= embeddings,
        )
        await db.commit()
    except HTTPException:
        await db.rollback()
        raise
    except SQLAlchemyError as exc:
        await db.rollback()
        raise HTTPException(status_code = 500, detail = "Database error during ingestion") from exc
    except Exception as exc:
        await db.rollback()
        raise HTTPException(status_code=502, detail=f"Ingestion failed : {exc}") from exc
    return IngestResponse(
        source = payload.source,
        doc_type=payload.doc_type,
        chunks_stored= stored_count,
    )