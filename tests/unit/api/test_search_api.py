from fastapi.testclient import TestClient

from app.api.routes.search import get_embedding_service, get_vector_store
from app.main import app
from app.vectorstores.base import VectorSearchResult


class FakeEmbeddingService:
    async def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    async def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[VectorSearchResult]:
        return [
            VectorSearchResult(
                id="doc-1:0",
                text="A relevant stored chunk.",
                metadata={"document_id": "doc-1", "chunk_index": 0},
                distance=0.2,
            )
        ][:top_k]


def setup_search_overrides():
    app.dependency_overrides[get_embedding_service] = lambda: FakeEmbeddingService()
    app.dependency_overrides[get_vector_store] = lambda: FakeVectorStore()


def clear_search_overrides():
    app.dependency_overrides.pop(get_embedding_service, None)
    app.dependency_overrides.pop(get_vector_store, None)


def test_search_endpoint_returns_results():
    setup_search_overrides()
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/search",
            json={"query": "semantic search", "top_k": 3},
        )

        assert response.status_code == 200
        assert response.json() == {
            "query": "semantic search",
            "results": [
                {
                    "id": "doc-1:0",
                    "text": "A relevant stored chunk.",
                    "metadata": {"document_id": "doc-1", "chunk_index": 0},
                    "distance": 0.2,
                }
            ],
            "total_results": 1,
        }
    finally:
        clear_search_overrides()


def test_search_endpoint_uses_default_top_k():
    setup_search_overrides()
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/search",
            json={"query": "semantic search"},
        )

        assert response.status_code == 200
        assert response.json()["query"] == "semantic search"
        assert response.json()["total_results"] == 1
    finally:
        clear_search_overrides()


def test_search_endpoint_rejects_empty_query():
    setup_search_overrides()
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/search",
            json={"query": ""},
        )

        assert response.status_code == 422
    finally:
        clear_search_overrides()


def test_search_endpoint_rejects_non_positive_top_k():
    setup_search_overrides()
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/search",
            json={"query": "query", "top_k": 0},
        )

        assert response.status_code == 422
    finally:
        clear_search_overrides()


def test_search_endpoint_maps_service_value_error_to_bad_request():
    class InvalidSearchService:
        async def search(self, query: str, top_k: int = 5):
            raise ValueError("query cannot be empty")

    from app.api.routes.search import get_search_service

    app.dependency_overrides[get_search_service] = lambda: InvalidSearchService()
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/search",
            json={"query": "   "},
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "query cannot be empty"
    finally:
        app.dependency_overrides.pop(get_search_service, None)
        clear_search_overrides()


def test_search_endpoint_returns_empty_results_when_no_match():
    class EmptyVectorStore:
        async def similarity_search(self, query_embedding: list[float], top_k: int = 5):
            return []

    app.dependency_overrides[get_embedding_service] = lambda: FakeEmbeddingService()
    app.dependency_overrides[get_vector_store] = lambda: EmptyVectorStore()
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/search",
            json={"query": "query"},
        )

        assert response.status_code == 200
        assert response.json()["results"] == []
        assert response.json()["total_results"] == 0
    finally:
        clear_search_overrides()
