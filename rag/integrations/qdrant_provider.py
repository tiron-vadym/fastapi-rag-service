from qdrant_client import QdrantClient

from rag.config import Settings


def build_qdrant_client(settings: Settings) -> QdrantClient | None:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)

    if settings.qdrant_host:
        return QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            api_key=settings.qdrant_api_key,
        )

    return None
