import asyncio
from typing import TypedDict

from google import genai
from google.genai import types
from google.genai.errors import ServerError
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import DocumentChunk
from app.repositories.chunk_repo import search_similar_chunks
from app.schemas import Citation, QueryResponse
from app.services.embeddings import embed_texts

FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-2.5-flash"]


class RAGSTATE(TypedDict):
    question: str
    active_query: str
    doc_type: str | None
    top_k: int
    chunks: list[DocumentChunk]
    has_good_chunks: bool
    rewritten_query: str | None
    used_fallback_search: bool
    retries: int
    answer: str
    citations: list[Citation]


class ChunkGrade(BaseModel):
    is_relevant: bool


def _candidate_models() -> list[str]:
    models = [settings.llm_model]
    for model_name in FALLBACK_MODELS:
        if model_name not in models:
            models.append(model_name)
    return models


async def _call_gemini(
    prompt: str,
    config: types.GenerateContentConfig | None = None,
) -> types.GenerateContentResponse:
    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(timeout=20000),
    )
    last_err: Exception | None = None

    for model_name in _candidate_models():
        for attempt in range(2):
            try:
                return await asyncio.to_thread(
                    client.models.generate_content,
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
            except ServerError as exc:
                last_err = exc
                if exc.code != 503:
                    raise
                await asyncio.sleep(0.4 * (attempt + 1))

    if last_err is not None:
        raise last_err
    raise RuntimeError("Gemini call failed without an explicit error.")


async def retrieve_node(state: RAGSTATE, db: AsyncSession) -> dict:
    # Turn the search question into a list of numbers (embedding)
    query_vectors = embed_texts([state["active_query"]], task_type="RETRIEVAL_QUERY")
    query_vector = query_vectors[0]

    # Ask pgvector for the closest matching chunks
    found_chunks = await search_similar_chunks(
        db=db,
        query_embedding=query_vector,
        top_k=state["top_k"],
        doc_type=state["doc_type"],
    )
    return {"chunks": found_chunks}


async def grade_chunks_node(state: RAGSTATE) -> dict:
    chunks = state["chunks"]
    if not chunks:
        return {"has_good_chunks": False}

    joined_text = "\n\n----\n\n".join(c.content for c in chunks)
    prompt = (
        f"Question: {state['question']}\n\n"
        f"Retrieved chunks:\n{joined_text}\n\n"
        "Do these chunks contain useful information to answer the question?"
    )
    response = await _call_gemini(
        prompt=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ChunkGrade,
        ),
    )
    grade = ChunkGrade.model_validate_json(response.text or '{"is_relevant": false}')
    return {"has_good_chunks": grade.is_relevant}


async def rewrite_query_node(state: RAGSTATE) -> dict:
    prompt = (
        "Rewrite this user question into a clear, keyword-rich search query "
        "for a document database. Return only the rewritten query.\n\n"
        f"Original question: {state['question']}"
    )
    response = await _call_gemini(prompt=prompt)
    better_query = (response.text or state["question"]).strip()
    return {
        "active_query": better_query,
        "rewritten_query": better_query,
        "used_fallback_search": True,
        "retries": state["retries"] + 1,
    }


async def generate_answer_node(state: RAGSTATE) -> dict:
    chunks = state["chunks"]
    citations = [
        Citation(
            source=c.source,
            doc_type=c.doc_type,
            chunk_index=c.chunk_index,
            snippet=c.content[:200],
        )
        for c in chunks
    ]
    if not chunks:
        return {
            "answer": "I could not find relevant information in the stored documents.",
            "citations": [],
        }

    context_block = "\n\n".join(
        f"[{c.source} | chunk {c.chunk_index}]: {c.content}" for c in chunks
    )
    prompt = (
        "Answer the user's question using ONLY the context below. "
        "If the context does not contain the answer, say you don't know.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {state['question']}"
    )
    response = await _call_gemini(prompt=prompt)
    return {
        "answer": (response.text or "").strip(),
        "citations": citations,
    }


def route_after_grading(state: RAGSTATE) -> str:
    if state["has_good_chunks"] or state["retries"] >= 1:
        return "generate_answer"
    return "rewrite_query"


def build_rag_graph(db: AsyncSession):
    graph = StateGraph(RAGSTATE)

    async def _retrieve(state: RAGSTATE):
        return await retrieve_node(state, db)

    graph.add_node("retrieve", _retrieve)
    graph.add_node("grade_chunks", grade_chunks_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("generate_answer", generate_answer_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade_chunks")
    graph.add_conditional_edges(
        "grade_chunks",
        route_after_grading,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate_answer", END)
    return graph.compile()


async def run_rag_query(
    db: AsyncSession,
    question: str,
    doc_type: str | None = None,
    top_k: int = 4,
) -> QueryResponse:
    app_graph = build_rag_graph(db)
    initial_state: RAGSTATE = {
        "question": question,
        "active_query": question,
        "doc_type": doc_type,
        "top_k": top_k,
        "chunks": [],
        "has_good_chunks": False,
        "rewritten_query": None,
        "used_fallback_search": False,
        "retries": 0,
        "answer": "",
        "citations": [],
    }
    final_state = await app_graph.ainvoke(initial_state)
    return QueryResponse(
        answer=final_state["answer"],
        rewritten_query=final_state["rewritten_query"] or "",
        used_fallback_search=final_state["used_fallback_search"],
        citations=final_state["citations"],
    )