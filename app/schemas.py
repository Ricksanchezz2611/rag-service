from pydantic import BaseModel, Field

class IngestRequest(BaseModel):
    source: str = Field(..., min_length = 1, max_length = 255)
    doc_type: str = Field(default = "general", min_length = 1, max_length = 255)
    content: str = Field(..., min_length = 1)

class IngestResponse(BaseModel):
    source : str
    doc_type: str
    chunks_stored : int

class Citation(BaseModel):
    source: str
    doc_type: str
    chunk_index: int
    snippet: str

class QueryRequest(BaseModel):
    question: str = Field(..., min_length = 1)
    doc_type: str | None = None
    top_k: int = Field(default = 4, ge = 1, le = 10)

class QueryResponse(BaseModel):
    answer : str
    rewritten_query : str | None = None
    used_fallback_search : bool
    citations : list[Citation]