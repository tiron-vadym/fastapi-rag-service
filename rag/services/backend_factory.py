from qdrant_client import QdrantClient

from rag.config import Settings
from rag.integrations.llamaindex_provider import LlamaIndexComponents
from rag.services.contracts import ChunkBackend
from rag.services.in_memory_backend import InMemoryChunkBackend
from rag.services.qdrant_backend import QdrantChunkBackend


def create_backend(
    settings: Settings,
    qdrant_client: QdrantClient | None,
    llamaindex_components: LlamaIndexComponents | None = None,
) -> ChunkBackend:
    if settings.retrieval_backend == "in_memory":
        return InMemoryChunkBackend()

    if settings.retrieval_backend == "qdrant":
        if qdrant_client is None:
            raise RuntimeError("Qdrant backend selected but Qdrant client is not configured")
        if llamaindex_components is None:
            raise RuntimeError("Qdrant backend requires LlamaIndex components (embedding + reranker)")
        return QdrantChunkBackend(
            client=qdrant_client,
            collection_name=settings.qdrant_collection,
            embedding_model=llamaindex_components.embedding_model,
            reranker_model=llamaindex_components.reranker_model,
            vector_size=settings.vector_size,
        )

    raise ValueError(f"Unsupported retrieval backend: {settings.retrieval_backend}")
