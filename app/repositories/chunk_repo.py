from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.models import DocumentChunk

async def upsert_chunks(
        db : AsyncSession,
        source: str,
        doc_type: str,
        chunks: list[str],
        embeddings: list[list[float]],
) -> int :
    rows = [
        {
            "source" : source,
            "doc_type" : doc_type,
            "chunk_index" : idx,
            "content" : text,
            "embedding": vector,
        }
        for idx, (text, vector) in enumerate(zip(chunks, embeddings))
    ]
    if not rows :
        return 0

    stmt = insert(DocumentChunk).values(rows).on_conflict_do_update(
        constraint = "uq_source_chunk_index",
        set_ = {
            "doc_type" : insert(DocumentChunk).excluded.doc_type,
            "content" : insert(DocumentChunk).excluded.content,
            "embedding" : insert(DocumentChunk).excluded.embedding,
        },
    )
    await db.execute(stmt)
    return len(rows)

async def search_similar_chunks(
        db : AsyncSession,
        query_embedding: list[float],
        top_k: int = 4,
        doc_type: str | None = None
) -> list[DocumentChunk]:
    distance = DocumentChunk.embedding.cosine_distance(query_embedding)
    stmt = select(DocumentChunk).order_by(distance).limit(top_k)
    if doc_type :
        stmt = stmt.where(DocumentChunk.doc_type == doc_type)
    result = await db.execute(stmt)
    return list(result.scalars().all())
