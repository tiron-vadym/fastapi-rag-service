from fastapi.testclient import TestClient

from rag.main import app


def test_search_and_generate_e2e() -> None:
    """End-to-end test: ingest → search → generate (without actual Gemini API call)."""
    with TestClient(app) as client:
        # Step 1: Ingest documents
        ingest_payload = {
            "documents": [
                {
                    "doc_id": "doc-1",
                    "text": "Qdrant is a vector database for semantic search and retrieval-augmented generation.",
                }
            ],
            "chunk_size": 20,
            "chunk_overlap": 5,
        }
        ingest_response = client.post("/api/ingest", json=ingest_payload)
        assert ingest_response.status_code == 200

        # Step 2: Search for relevant chunks
        search_payload = {
            "query": "What is Qdrant?",
            "top_k": 3,
            "rerank_top_n": 2,
        }
        search_response = client.post("/api/search", json=search_payload)
        assert search_response.status_code == 200
        search_data = search_response.json()
        assert len(search_data["results"]) >= 1

        # Step 3: Try to generate (will fail without API key, but endpoint should be available)
        context = [result["text"] for result in search_data["results"]]
        generate_payload = {
            "query": "What is Qdrant?",
            "context": context,
            "max_tokens": 256,
        }
        generate_response = client.post("/api/generate", json=generate_payload)
        # Without GEMINI_API_KEY set, should get 503
        assert generate_response.status_code == 503 or generate_response.status_code == 200

