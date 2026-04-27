from qdrant_client import QdrantClient

from rag.config import Settings
from rag.integrations.llamaindex_provider import build_llamaindex_components
from rag.services.backend_factory import create_backend
from rag.services.in_memory_backend import InMemoryChunkBackend
from rag.services.qdrant_backend import QdrantChunkBackend


def test_create_backend_in_memory() -> None:
    settings = Settings(retrieval_backend="in_memory")
    backend = create_backend(settings=settings, qdrant_client=None)
    assert isinstance(backend, InMemoryChunkBackend)


def test_create_backend_qdrant() -> None:
    settings = Settings(retrieval_backend="qdrant", qdrant_collection="test_chunks")
    client = QdrantClient(location=":memory:")
    llamaindex = build_llamaindex_components(settings)
    try:
        backend = create_backend(
            settings=settings,
            qdrant_client=client,
            llamaindex_components=llamaindex,
        )
        assert isinstance(backend, QdrantChunkBackend)

        created = backend.ingest(
            documents=[("doc-1", "Qdrant is a vector database used in RAG systems")],
            chunk_size=20,
            chunk_overlap=5,
        )
        assert created >= 1

        total_candidates, results = backend.search(
            query="vector database",
            top_k=3,
            rerank_top_n=2,
        )
        assert total_candidates >= 1
        assert len(results) >= 1
    finally:
        client.close()
