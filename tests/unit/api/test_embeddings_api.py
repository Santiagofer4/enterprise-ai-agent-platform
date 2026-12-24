from fastapi.testclient import TestClient

from app.api.routes.embeddings import get_embedding_provider
from app.main import app


class FakeEmbeddingProvider:
    def __init__(self):
        self.document_texts = None
        self.query_text = None

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_texts = texts
        return [[0.1, 0.2, 0.3] for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.query_text = text
        return [0.4, 0.5, 0.6]


def test_embed_documents_endpoint_returns_vectors_and_dimension():
    provider = FakeEmbeddingProvider()

    app.dependency_overrides[get_embedding_provider] = lambda: provider
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/embeddings/documents",
            json={"texts": ["first", "second"]},
        )

        assert response.status_code == 200
        assert response.json() == {
            "embeddings": [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]],
            "embedding_dimension": 3,
        }
        assert provider.document_texts == ["first", "second"]
    finally:
        app.dependency_overrides.pop(get_embedding_provider, None)


def test_embed_documents_endpoint_rejects_empty_texts_list():
    app.dependency_overrides[get_embedding_provider] = lambda: FakeEmbeddingProvider()
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/embeddings/documents",
            json={"texts": []},
        )

        assert response.status_code == 422
    finally:
        app.dependency_overrides.pop(get_embedding_provider, None)


def test_embed_query_endpoint_returns_vector_and_dimension():
    provider = FakeEmbeddingProvider()

    app.dependency_overrides[get_embedding_provider] = lambda: provider
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/embeddings/query",
            json={"text": "search query"},
        )

        assert response.status_code == 200
        assert response.json() == {
            "embedding": [0.4, 0.5, 0.6],
            "embedding_dimension": 3,
        }
        assert provider.query_text == "search query"
    finally:
        app.dependency_overrides.pop(get_embedding_provider, None)


def test_embed_query_endpoint_rejects_empty_text():
    app.dependency_overrides[get_embedding_provider] = lambda: FakeEmbeddingProvider()
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/embeddings/query",
            json={"text": ""},
        )

        assert response.status_code == 422
    finally:
        app.dependency_overrides.pop(get_embedding_provider, None)
