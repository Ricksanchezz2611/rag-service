from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    gemini_api_key: str
    database_url: str
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    llm_model: str = "gemini-3.5-flash-lite"

    model_config = SettingsConfigDict(env_file = ".env", extra = "ignore")

settings = Settings()