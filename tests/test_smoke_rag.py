from fastapi.testclient import TestClient

from rag.main import app


def test_ingest_and_search_smoke() -> None:
    with TestClient(app) as client:
        ingest_payload = {
            "documents": [
                {
                    "doc_id": "doc-1",
                    "text": "FastAPI is a modern rag framework for building APIs with Python.",
                },
                {
                    "doc_id": "doc-2",
                    "text": "Qdrant is a vector database often used in retrieval-augmented generation systems.",
                },
            ],
            "chunk_size": 20,
            "chunk_overlap": 5,
        }
        ingest_response = client.post("/api/ingest", json=ingest_payload)
        assert ingest_response.status_code == 200
        ingest_data = ingest_response.json()
        assert ingest_data["documents_ingested"] == 2
        assert ingest_data["chunks_created"] >= 2

        search_payload = {
            "query": "Which component is a vector database?",
            "top_k": 3,
            "rerank_top_n": 2,
        }
        search_response = client.post("/api/search", json=search_payload)
        assert search_response.status_code == 200
        search_data = search_response.json()
        assert search_data["total_candidates"] >= 1
        assert len(search_data["results"]) >= 1
        assert search_data["results"][0]["doc_id"] in {"doc-1", "doc-2"}
