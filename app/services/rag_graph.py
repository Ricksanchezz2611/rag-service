from typing import TypedDict
from app.models import DocumentChunk
from app.schemas import Citation
from sqlalchemy.ext.asyncio import AsyncSession
from app.repositories.chunk_repo import search_similar_chunks
from app.services.embeddings import embed_texts
from google import genai
from google.genai import types
from pydantic import BaseModel
from app.config import settings
from langgraph.graph import END, START, StateGraph
from app.schemas import QueryResponse


class RAGSTATE(TypedDict):
    question: str
    active_query: str
    doc_type: str | None
    top_k : int
    chunks : list[DocumentChunk]
    has_good_chunks : bool
    rewritten_query: str| None
    used_fallback_search: bool
    retries: int
    answer: str
    citations: list[Citation]

class ChunkGrade(BaseModel):
    is_relevant: bool

async def retrieve_node(state : RAGSTATE, db : AsyncSession) -> dict:
    #turn the search question into a list of numbers (embedding)
    query_vectors = embed_texts([state["active_query"]], task_type= "RETRIEVAL_QUERY")
    query_vector = query_vectors[0]
    #Ask pgvector for the closet matching chunks(embeddings)
    found_chunks = await search_similar_chunks(
        db = db,
        query_embedding= query_vector,
        top_k = state["top_k"],
        doc_type= state["doc_type"],
    )
    return {"chunks" : found_chunks }

#are these chunks really helpful ?
#so we grade this chunks using llm
async def grade_chunks_node(state : RAGSTATE) -> dict:
    chunks = state["chunks"]
    if not chunks:
        return {"has_good_chunks" : False}
    joined_text = "\n\n----\n\n".join(c.content for c in chunks)
    client = genai.Client(api_key= settings.gemini_api_key)
    prompt = (
        f"Question : {state['question']}\n\n"
        f"Retrieved chunks: \n{joined_text}\n\n"
        "Do these chunks contain useful information to answer the question?"
    )
    response = client.models.generate_content(
        model = settings.llm_model,
        contents= prompt,
        config= types.GenerateContentConfig(
            response_mime_type = "application/json",
            response_schema=ChunkGrade,
            temperature=0,
        ),
    )
    grade = ChunkGrade.model_validate_json(response.text)
    return {"has_good_chunks" : grade.is_relevant}

#if grade_chunks says the chunks aren't good and we haven't retired yet(retries < 1) we ask
#llm to write a clearer search query so retrieve can try one more time.
async def rewrite_query_node(state : RAGSTATE) -> dict :
    client = genai.Client(api_key=settings.gemini_api_key)
    prompt = (
        "Rewrite this user question into a clear, keyword-rich search query"
        "or a document database. return only the rewritten query.\n\n"
        f"Original question: {state['question']}"
    )
    response = client.models.generate_content(
        model = settings.llm_model,
        contents = prompt,
        config = types.GenerateContentConfig(
            temperature=0.2
        ),
    )
    better_query = (response.text or state["question"]).strip()
    return {
        "active_query" : better_query,
        "rewritten_query" : better_query,
        "used_fallback_search" : True,
        "retries" : state["retries"] + 1,
    }

async def generate_answer_node(state: RAGSTATE) -> dict:
    chunks = state["chunks"]
    citations = [
        Citation(
            source = c.source,
            doc_type = c.doc_type,
            chunk_index = c.chunk_index,
            snippet= c.content[:200],
        )
        for c in chunks
    ]
    if not chunks:
        return {
            "answer": "I could not find relevant information in the stored documents.",
            "citations": [],
        }
    context_block = "\n\n".join(
        f"[{c.source} | chunk {c.chunk_index}] : {c.content}" for c in chunks
    )
    client = genai.Client(api_key = settings.gemini_api_key)
    prompt = (
        "Answer the user's question using ONLY the context below. "
        "If the context does not contain the answer, say you don't know.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {state['question']}"
    )
    response = client.models.generate_content(
        model = settings.llm_model,
        contents = prompt,
        config = types.GenerateContentConfig(temperature = 0.2)
    )
    return {
        "answer" : (response.text or "").strip(),
        "citations" : citations,
    }

#connecting the arrows or BUILDING THE LANGGRAPH!!!!
def route_after_grading(state : RAGSTATE) -> str:
    if(state["has_good_chunks"] or state["retries"] >= 1):
        return "generate_answer"
    return "rewrite_query"

def build_rag_graph(db: AsyncSession):
    graph = StateGraph(RAGSTATE)
    async def _retrieve(state : RAGSTATE):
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
            "generate_answer" : "generate_answer",
            "rewrite_query": "rewrite_query",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate_answer", END)
    return graph.compile()

async def run_rag_query(
        db : AsyncSession,
        question : str,
        doc_type: str | None = None,
        top_k: int = 4
) -> QueryResponse:
    app_graph = build_rag_graph(db)
    initial_state : RAGSTATE = {
        "question" : question,
        "active_query" : question,
        "doc_type" : doc_type,
        "top_k" : top_k,
        "chunks" : [],
        "has_good_chunks" : False,
        "rewritten_query" : None,
        "used_fallback_search" : False,
        "retries" : 0,
        "answer" : "",
        "citations": [],
    }
    final_state = await app_graph.ainvoke(initial_state)
    return QueryResponse(
        answer = final_state["answer"],
        rewritten_query = final_state["rewritten_query"],
        used_fallback_search= final_state["used_fallback_search"],
        citations = final_state["citations"],
    )

