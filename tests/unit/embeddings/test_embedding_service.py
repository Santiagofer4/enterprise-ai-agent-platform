import pytest

from app.embeddings.embedding_service import EmbeddingService


class FakeEmbeddingProvider:
    def __init__(self):
        self.document_texts = None
        self.query_text = None
        self.document_calls = 0
        self.query_calls = 0

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_texts = texts
        self.document_calls += 1
        return [[0.1, 0.2] for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.query_text = text
        self.query_calls += 1
        return [0.3, 0.4]


@pytest.mark.asyncio
async def test_embed_documents_delegates_to_provider():
    provider = FakeEmbeddingProvider()
    service = EmbeddingService(provider)
    texts = ["first document", "second document"]

    result = await service.embed_documents(texts)

    assert result == [[0.1, 0.2], [0.1, 0.2]]
    assert provider.document_texts == texts
    assert provider.document_calls == 1


@pytest.mark.asyncio
async def test_embed_documents_empty_list_is_delegated():
    provider = FakeEmbeddingProvider()
    service = EmbeddingService(provider)

    result = await service.embed_documents([])

    assert result == []
    assert provider.document_texts == []
    assert provider.document_calls == 1


@pytest.mark.asyncio
async def test_embed_query_delegates_to_provider():
    provider = FakeEmbeddingProvider()
    service = EmbeddingService(provider)
    query = "semantic search"

    result = await service.embed_query(query)

    assert result == [0.3, 0.4]
    assert provider.query_text == query
    assert provider.query_calls == 1
