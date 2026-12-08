from pgvector.sqlalchemy import Vector
from sqlalchemy import Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.config import settings
from app.database import Base

class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("source", "chunk_index", name = "uq_source_chunk_index"),
        Index(
            "ix_document_chunks_embedding_vector",
            "embedding",
            postgresql_using = "hnsw",
            postgresql_with = {"m" : 16, "ef_construction" : 64},
            postgresql_ops = {"embedding":"vector_cosine_ops"},
        ),
    )

    id : Mapped[int] = mapped_column(Integer, primary_key = True, index = True)
    source : Mapped[str] = mapped_column(String(255), index = True, nullable = False)
    doc_type: Mapped[str] = mapped_column(String(64), index = True, default = "general", nullable = False)
    chunk_index : Mapped[int] = mapped_column(Integer, nullable = False)
    content : Mapped[str] = mapped_column(Text, nullable = False)
    embedding: Mapped[list[float]] = mapped_column(Vector(settings.embedding_dim), nullable = False)
