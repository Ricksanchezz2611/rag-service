from google import genai
from google.genai import types
from app.config import settings

def get_genai_client() -> genai.Client:
    return genai.Client(api_key=settings.gemini_api_key)

def embed_texts(texts:list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]] :
    if not texts:
        return []
    client = get_genai_client()
    response = client.models.embed_content(
        model = settings.embedding_model,
        contents = texts,
        config = types.EmbedContentConfig(
            task_type = task_type,
            output_dimensionality=settings.embedding_dim
        ),
    )
    return [item.values for item in response.embeddings if item.values is not None]