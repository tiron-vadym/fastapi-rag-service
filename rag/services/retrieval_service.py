from dataclasses import dataclass

from rag.models import ChunkSearchResult
from rag.services.contracts import ChunkBackend


@dataclass(slots=True)
class IngestStats:
    documents_ingested: int
    chunks_created: int
    total_chunks: int


class RetrievalService:
    def __init__(self, backend: ChunkBackend) -> None:
        self._backend = backend

    def ingest_documents(self, documents: list[tuple[str, str]], chunk_size: int, chunk_overlap: int) -> IngestStats:
        created = self._backend.ingest(
            documents=documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return IngestStats(
            documents_ingested=len(documents),
            chunks_created=created,
            total_chunks=self._backend.total_chunks,
        )

    def search(self, query: str, top_k: int, rerank_top_n: int) -> tuple[int, list[ChunkSearchResult]]:
        return self._backend.search(
            query=query,
            top_k=top_k,
            rerank_top_n=rerank_top_n,
        )
