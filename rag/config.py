from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "FastAPI RAG Service"
    app_version: str = "0.1.0"
    retrieval_backend: Literal["in_memory", "qdrant"] = "in_memory"
    qdrant_url: str | None = None
    qdrant_host: str | None = None
    qdrant_port: int = Field(default=6333, ge=1, le=65535)
    qdrant_api_key: str | None = None
    qdrant_collection: str = "rag_chunks"
    vector_size: int | None = Field(default=None, ge=8)
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    reranker_model_name: str = "BAAI/bge-reranker-base"
    gemini_api_key: str | None = None
    gemini_model_name: str = "gemini-1.5-flash"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
