from contextlib import asynccontextmanager
import asyncio
from typing import Any

from fastapi import FastAPI, status
from fastapi.responses import JSONResponse

from rag import routes
from rag.config import get_settings
from rag.integrations.llamaindex_provider import build_llamaindex_components
from rag.integrations.qdrant_provider import build_qdrant_client
from rag.services.generation_service import GenerationService
from rag.services.backend_factory import create_backend
from rag.services.retrieval_service import RetrievalService

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = settings
    app.state.qdrant_client = build_qdrant_client(settings)
    app.state.llamaindex = build_llamaindex_components(settings)
    backend = create_backend(
        settings=settings,
        qdrant_client=app.state.qdrant_client,
        llamaindex_components=app.state.llamaindex,
    )
    app.state.retrieval_service = RetrievalService(backend=backend)
    app.state.generation_service = GenerationService(settings=settings)
    try:
        yield
    finally:
        client = getattr(app.state, "qdrant_client", None)
        if client is not None:
            client.close()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)

router = getattr(routes, "router", None)
if router is not None:
    app.include_router(router)


@app.get("/health", tags=["system"])
async def health() -> JSONResponse:
    runtime_settings = getattr(app.state, "settings", settings)
    if runtime_settings.retrieval_backend != "qdrant":
        payload = {
            "status": "ok",
            "services": {
                "api": "ok",
                "retrieval_backend": runtime_settings.retrieval_backend,
                "qdrant": {
                    "status": "skipped",
                    "reason": "Qdrant health check is skipped for non-qdrant backend.",
                },
            },
        }
        return JSONResponse(status_code=status.HTTP_200_OK, content=payload)

    qdrant_client = getattr(app.state, "qdrant_client", None)

    if qdrant_client is None:
        payload = {
            "status": "degraded",
            "services": {
                "api": "ok",
                "qdrant": {
                    "status": "degraded",
                    "reason": "Qdrant is not configured. Set QDRANT_URL or QDRANT_HOST/QDRANT_PORT.",
                },
            },
        }
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload)

    try:
        await asyncio.to_thread(qdrant_client.get_collections)
    except Exception as exc:  # noqa: BLE001
        payload = {
            "status": "down",
            "services": {
                "api": "ok",
                "qdrant": {
                    "status": "down",
                    "reason": f"Qdrant check failed: {exc}",
                },
            },
        }
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload)

    payload = {
        "status": "ok",
        "services": {
            "api": "ok",
            "qdrant": {
                "status": "ok",
            },
        },
    }
    return JSONResponse(status_code=status.HTTP_200_OK, content=payload)


@app.get("/", tags=["system"])
async def root() -> dict[str, Any]:
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
    }
