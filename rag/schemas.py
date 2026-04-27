from pydantic import BaseModel, Field, field_validator


def is_english_text(text: str) -> bool:
    """Check if text is primarily English (ASCII + common Latin chars)."""
    non_ascii = sum(1 for c in text if ord(c) > 127)
    return non_ascii / len(text) < 0.1 if text else False


class IngestDocument(BaseModel):
    doc_id: str = Field(..., min_length=1, description="Document identifier")
    text: str = Field(..., min_length=1, description="Raw document text")

    @field_validator("text")
    @staticmethod
    def validate_english(value: str) -> str:
        if not is_english_text(value):
            raise ValueError("Document text must be in English (ASCII-primarily)")
        return value


class IngestRequest(BaseModel):
    documents: list[IngestDocument] = Field(..., min_length=1)
    chunk_size: int = Field(default=120, ge=20, le=1000)
    chunk_overlap: int = Field(default=20, ge=0, le=200)

    @field_validator("chunk_overlap")
    @staticmethod
    def validate_overlap(value: int, info):
        chunk_size = info.data.get("chunk_size", 120)
        if value >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return value


class IngestResponse(BaseModel):
    documents_ingested: int
    chunks_created: int
    total_chunks: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=5, ge=1, le=20)
    rerank_top_n: int = Field(default=3, ge=1, le=20)

    @field_validator("query")
    @staticmethod
    def validate_english(value: str) -> str:
        if not is_english_text(value):
            raise ValueError("Query must be in English (ASCII-primarily)")
        return value


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    score: float


class SearchResponse(BaseModel):
    query: str
    total_candidates: int
    results: list[RetrievedChunk]


class GenerateRequest(BaseModel):
    query: str = Field(..., min_length=2, description="User question in English")
    context: list[str] = Field(..., min_length=1, description="Context chunks for answer generation")
    max_tokens: int = Field(default=512, ge=50, le=2048)

    @field_validator("query")
    @staticmethod
    def validate_english(value: str) -> str:
        if not is_english_text(value):
            raise ValueError("Query must be in English (ASCII-primarily)")
        return value


class GenerateResponse(BaseModel):
    query: str
    answer: str
    context_chunks_used: int
