from typing import Protocol

from rag.models import ChunkSearchResult


class ChunkBackend(Protocol):
    @property
    def total_chunks(self) -> int:
        ...

    def ingest(self, documents: list[tuple[str, str]], chunk_size: int, chunk_overlap: int) -> int:
        ...

    def search(self, query: str, top_k: int, rerank_top_n: int) -> tuple[int, list[ChunkSearchResult]]:
        ...
