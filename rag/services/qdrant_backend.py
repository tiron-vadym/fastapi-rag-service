import re
import uuid

from sentence_transformers import CrossEncoder, SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http.models import CountResult, Distance, PointStruct, VectorParams

from rag.models import ChunkSearchResult

TOKEN_RE = re.compile(r"[a-z0-9']+")


class QdrantChunkBackend:
    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedding_model: SentenceTransformer,
        reranker_model: CrossEncoder,
        vector_size: int | None = None,
    ) -> None:
        self._client = client
        self._collection_name = collection_name
        self._embedding_model = embedding_model
        self._reranker_model = reranker_model
        self._vector_size = vector_size or len(embedding_model.encode("test"))
        self._ensure_collection()

    @property
    def total_chunks(self) -> int:
        result = self._client.count(collection_name=self._collection_name, exact=True)
        if isinstance(result, CountResult):
            return result.count
        return int(result.count)

    def ingest(self, documents: list[tuple[str, str]], chunk_size: int, chunk_overlap: int) -> int:
        points: list[PointStruct] = []
        created = 0

        for doc_id, text in documents:
            for index, chunk_text in enumerate(self._chunk_text(text, chunk_size, chunk_overlap), start=1):
                chunk_id = f"{doc_id}-{index}"
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))
                points.append(
                    PointStruct(
                        id=point_id,
                        vector=self._embed(chunk_text),
                        payload={
                            "chunk_id": chunk_id,
                            "doc_id": doc_id,
                            "text": chunk_text,
                        },
                    )
                )
                created += 1

        if points:
            self._client.upsert(collection_name=self._collection_name, points=points, wait=True)

        return created

    def search(self, query: str, top_k: int, rerank_top_n: int) -> tuple[int, list[ChunkSearchResult]]:
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return 0, []

        fetch_limit = max(top_k, rerank_top_n) * 3
        query_result = self._client.query_points(
            collection_name=self._collection_name,
            query=self._embed(query),  # type: ignore[arg-type]
            with_payload=True,
            limit=fetch_limit,
        )

        points = list(query_result.points)
        if not points:
            return 0, []

        candidates: list[tuple[ChunkSearchResult, float]] = []
        for point in points:
            payload = point.payload or {}
            item = ChunkSearchResult(
                chunk_id=str(payload.get("chunk_id", point.id)),
                doc_id=str(payload.get("doc_id", "")),
                text=str(payload.get("text", "")),
                score=round(float(point.score or 0.0), 4),
            )
            candidates.append((item, item.score))

        reranked = self._rerank(query, candidates, rerank_top_n)
        limited = [item for item, _ in reranked[:top_k]]
        return len(candidates), limited

    def _ensure_collection(self) -> None:
        if self._client.collection_exists(self._collection_name):
            return
        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config=VectorParams(size=self._vector_size, distance=Distance.COSINE),
        )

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
    def _tokenize(text: str) -> list[str]:
        return TOKEN_RE.findall(text.lower())

    def _embed(self, text: str) -> list[float]:
        embedding = self._embedding_model.encode(text, convert_to_tensor=False)
        return embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)

    def _rerank(
        self,
        query: str,
        candidates: list[tuple[ChunkSearchResult, float]],
        rerank_top_n: int,
    ) -> list[tuple[ChunkSearchResult, float]]:
        if not candidates:
            return []

        texts = [item.text for item, _ in candidates]
        scores = self._reranker_model.predict([[query, text] for text in texts])

        reranked: list[tuple[ChunkSearchResult, float]] = []
        for (item, _), score in zip(candidates, scores):
            reranked.append((item, float(score)))

        reranked.sort(key=lambda x: x[1], reverse=True)
        if rerank_top_n < len(reranked):
            return reranked[:rerank_top_n] + reranked[rerank_top_n:]
        return reranked
