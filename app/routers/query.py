from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from app.database import get_db
from app.schemas import QueryRequest, QueryResponse
from app.services.rag_graph import run_rag_query

router = APIRouter(prefix = "/query", tags=["query"])

@router.post("", response_model=QueryResponse)
async def query_documents(
    payload: QueryRequest,
    db: AsyncSession = Depends(get_db)
) -> QueryResponse:
    try :
        return await run_rag_query(
            db = db,
            question= payload.question,
            doc_type= payload.doc_type,
            top_k= payload.top_k
        )
    except Exception as exc :
        raise HTTPException(status_code= 502, detail=f"RAG query failed : {exc}") from exc