from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.search_service import SearchService
from app.vectorstores.base import VectorSearchResult


@pytest.fixture
def search_dependencies():
    embedding_service = MagicMock()
    embedding_service.embed_query = AsyncMock(return_value=[0.11, 0.22, 0.33])

    vector_store = MagicMock()
    vector_store.similarity_search = AsyncMock(
        return_value=[
            VectorSearchResult(
                id="doc-1:0",
                text="Relevant chunk",
                metadata={"document_id": "doc-1", "chunk_index": 0},
                distance=0.15,
            )
        ]
    )

    return embedding_service, vector_store


@pytest.mark.asyncio
async def test_search_embeds_query_and_delegates_to_vector_store(search_dependencies):
    embedding_service, vector_store = search_dependencies
    service = SearchService(embedding_service, vector_store)

    result = await service.search("semantic query", top_k=3)

    assert result == [
        VectorSearchResult(
            id="doc-1:0",
            text="Relevant chunk",
            metadata={"document_id": "doc-1", "chunk_index": 0},
            distance=0.15,
        )
    ]
    embedding_service.embed_query.assert_awaited_once_with("semantic query")
    vector_store.similarity_search.assert_awaited_once_with(
        query_embedding=[0.11, 0.22, 0.33],
        top_k=3,
    )


@pytest.mark.asyncio
async def test_search_uses_default_top_k(search_dependencies):
    embedding_service, vector_store = search_dependencies
    service = SearchService(embedding_service, vector_store)

    await service.search("semantic query")

    vector_store.similarity_search.assert_awaited_once_with(
        query_embedding=[0.11, 0.22, 0.33],
        top_k=5,
    )


@pytest.mark.parametrize("query", ["", " ", "\n\t"])
@pytest.mark.asyncio
async def test_search_rejects_blank_query_without_dependencies(query, search_dependencies):
    embedding_service, vector_store = search_dependencies
    service = SearchService(embedding_service, vector_store)

    with pytest.raises(ValueError, match="query cannot be empty"):
        await service.search(query)

    embedding_service.embed_query.assert_not_awaited()
    vector_store.similarity_search.assert_not_awaited()


@pytest.mark.parametrize("top_k", [0, -1, -5])
@pytest.mark.asyncio
async def test_search_rejects_non_positive_top_k(top_k, search_dependencies):
    embedding_service, vector_store = search_dependencies
    service = SearchService(embedding_service, vector_store)

    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        await service.search("valid query", top_k=top_k)

    embedding_service.embed_query.assert_not_awaited()
    vector_store.similarity_search.assert_not_awaited()


@pytest.mark.asyncio
async def test_search_returns_empty_list_when_vector_store_has_no_matches(search_dependencies):
    embedding_service, vector_store = search_dependencies
    vector_store.similarity_search.return_value = []
    service = SearchService(embedding_service, vector_store)

    result = await service.search("query with no matches")

    assert result == []


@pytest.mark.asyncio
async def test_search_propagates_embedding_service_error(search_dependencies):
    embedding_service, vector_store = search_dependencies
    embedding_service.embed_query.side_effect = RuntimeError("embedding failure")
    service = SearchService(embedding_service, vector_store)

    with pytest.raises(RuntimeError, match="embedding failure"):
        await service.search("valid query")

    vector_store.similarity_search.assert_not_awaited()


@pytest.mark.asyncio
async def test_search_propagates_vector_store_error(search_dependencies):
    embedding_service, vector_store = search_dependencies
    vector_store.similarity_search.side_effect = RuntimeError("search failure")
    service = SearchService(embedding_service, vector_store)

    with pytest.raises(RuntimeError, match="search failure"):
        await service.search("valid query")
