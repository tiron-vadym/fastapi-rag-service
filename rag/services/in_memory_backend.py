import math
import re

from rag.models import ChunkSearchResult, StoredChunk

TOKEN_RE = re.compile(r"[a-z0-9']+")


class InMemoryChunkBackend:
    def __init__(self) -> None:
        self._chunks: list[StoredChunk] = []

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)

    def ingest(self, documents: list[tuple[str, str]], chunk_size: int, chunk_overlap: int) -> int:
        created = 0
        for doc_id, text in documents:
            for index, chunk_text in enumerate(self._chunk_text(text, chunk_size, chunk_overlap), start=1):
                self._chunks.append(StoredChunk(chunk_id=f"{doc_id}-{index}", doc_id=doc_id, text=chunk_text))
                created += 1
        return created

    def search(self, query: str, top_k: int, rerank_top_n: int) -> tuple[int, list[ChunkSearchResult]]:
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return 0, []

        scored = []
        for chunk in self._chunks:
            score = self._similarity_score(query_tokens, self._tokenize(chunk.text))
            if score > 0:
                scored.append((chunk, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        candidates = scored[: max(top_k, rerank_top_n)]
        reranked = self._rerank(query, candidates, rerank_top_n)
        limited = reranked[:top_k]

        results = [
            ChunkSearchResult(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                score=round(score, 4),
            )
            for chunk, score in limited
        ]
        return len(scored), results

    @staticmethod
    def _chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
        words = text.split()
        if not words:
            return []

        chunks = []
        step = max(1, chunk_size - chunk_overlap)
        for start in range(0, len(words), step):
            end = start + chunk_size
            part = words[start:end]
            if part:
                chunks.append(" ".join(part))
            if end >= len(words):
                break
        return chunks

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(TOKEN_RE.findall(text.lower()))

    @staticmethod
    def _similarity_score(query_tokens: set[str], chunk_tokens: set[str]) -> float:
        if not chunk_tokens:
            return 0.0
        intersection = len(query_tokens.intersection(chunk_tokens))
        if intersection == 0:
            return 0.0
        return intersection / math.sqrt(len(query_tokens) * len(chunk_tokens))

    @staticmethod
    def _rerank(query: str, candidates: list[tuple[StoredChunk, float]], rerank_top_n: int) -> list[tuple[StoredChunk, float]]:
        query_lower = query.lower()
        reranked = []
        for chunk, base_score in candidates:
            bonus = 0.15 if query_lower in chunk.text.lower() else 0.0
            reranked.append((chunk, base_score + bonus))

        reranked.sort(key=lambda item: item[1], reverse=True)
        if rerank_top_n < len(reranked):
            top = reranked[:rerank_top_n]
            rest = reranked[rerank_top_n:]
            return top + rest
        return reranked
