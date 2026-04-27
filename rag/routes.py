from fastapi import APIRouter, HTTPException, Request

from rag.schemas import (
    GenerateRequest,
    GenerateResponse,
    IngestRequest,
    IngestResponse,
    RetrievedChunk,
    SearchRequest,
    SearchResponse,
)
from rag.services.generation_service import GenerationService
from rag.services.retrieval_service import RetrievalService

router = APIRouter(prefix="/api", tags=["retrieval"])


def _get_service(request: Request) -> RetrievalService:
    service = getattr(request.app.state, "retrieval_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Retrieval service is not initialized")
    return service


def _get_generation_service(request: Request) -> GenerationService:
    service = getattr(request.app.state, "generation_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Generation service is not initialized")
    return service


@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents(payload: IngestRequest, request: Request) -> IngestResponse:
    service = _get_service(request)
    docs = [(doc.doc_id, doc.text) for doc in payload.documents]

    stats = service.ingest_documents(
        documents=docs,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )

    return IngestResponse(
        documents_ingested=stats.documents_ingested,
        chunks_created=stats.chunks_created,
        total_chunks=stats.total_chunks,
    )


@router.post("/search", response_model=SearchResponse)
async def search_documents(payload: SearchRequest, request: Request) -> SearchResponse:
    service = _get_service(request)

    total_candidates, raw_results = service.search(
        query=payload.query,
        top_k=payload.top_k,
        rerank_top_n=payload.rerank_top_n,
    )

    results = [
        RetrievedChunk(
            chunk_id=item.chunk_id,
            doc_id=item.doc_id,
            text=item.text,
            score=item.score,
        )
        for item in raw_results
    ]

    return SearchResponse(
        query=payload.query,
        total_candidates=total_candidates,
        results=results,
    )


@router.post("/generate", response_model=GenerateResponse)
async def generate_answer(payload: GenerateRequest, request: Request) -> GenerateResponse:
    service = _get_generation_service(request)

    if not service.is_configured():
        raise HTTPException(
            status_code=503,
            detail="Generation service is not configured. Set GEMINI_API_KEY.",
        )

    answer = service.generate_answer(
        query=payload.query,
        context=payload.context,
        max_tokens=payload.max_tokens,
    )

    return GenerateResponse(
        query=payload.query,
        answer=answer,
        context_chunks_used=len(payload.context),
    )

