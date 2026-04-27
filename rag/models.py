from dataclasses import dataclass


@dataclass(slots=True)
class StoredChunk:
    chunk_id: str
    doc_id: str
    text: str


@dataclass(slots=True)
class ChunkSearchResult:
    chunk_id: str
    doc_id: str
    text: str
    score: float
