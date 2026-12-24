from unittest.mock import MagicMock

import pytest

from app.services.document_service import ProcessedChunk
from app.vectorstores import chroma
from app.vectorstores.base import VectorSearchResult


@pytest.fixture
def fake_chroma(monkeypatch):
    store = MagicMock()
    constructor = MagicMock(return_value=store)
    monkeypatch.setattr(chroma, "Chroma", constructor)

    async def fake_to_thread(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(chroma.asyncio, "to_thread", fake_to_thread)
    return constructor, store


def test_chroma_vector_store_initializes_collection(fake_chroma):
    constructor, _ = fake_chroma

    chroma.ChromaVectorStore(
        persist_directory="./test-data/chroma",
        collection_name="test-documents",
    )

    constructor.assert_called_once_with(
        collection_name="test-documents",
        persist_directory="./test-data/chroma",
    )


@pytest.mark.asyncio
async def test_add_chunks_returns_empty_for_empty_input(fake_chroma):
    _, store = fake_chroma
    vector_store = chroma.ChromaVectorStore()

    result = await vector_store.add_chunks("doc-empty", [])

    assert result == []
    store.add_texts.assert_not_called()


@pytest.mark.asyncio
async def test_add_chunks_sends_texts_embeddings_ids_and_metadata(fake_chroma):
    _, store = fake_chroma
    vector_store = chroma.ChromaVectorStore()
    chunks = [
        ProcessedChunk(index=0, text="alpha", embedding=[0.1, 0.2]),
        ProcessedChunk(index=1, text="beta", embedding=[0.3, 0.4]),
    ]

    result = await vector_store.add_chunks("doc-123", chunks)

    assert result == ["doc-123:0", "doc-123:1"]
    store.add_texts.assert_called_once_with(
        texts=["alpha", "beta"],
        metadatas=[
            {"document_id": "doc-123", "chunk_index": 0, "chunk_id": "doc-123:0"},
            {"document_id": "doc-123", "chunk_index": 1, "chunk_id": "doc-123:1"},
        ],
        ids=["doc-123:0", "doc-123:1"],
        embeddings=[[0.1, 0.2], [0.3, 0.4]],
    )


@pytest.mark.asyncio
async def test_similarity_search_maps_chroma_documents_to_results(fake_chroma):
    _, store = fake_chroma
    document_one = MagicMock()
    document_one.page_content = "alpha text"
    document_one.metadata = {
        "document_id": "doc-1",
        "chunk_index": 0,
        "chunk_id": "doc-1:0",
    }
    document_two = MagicMock()
    document_two.page_content = "beta text"
    document_two.metadata = {
        "document_id": "doc-2",
        "chunk_index": 1,
        "chunk_id": "doc-2:1",
    }
    store.similarity_search_by_vector_with_relevance_scores.return_value = [
        (document_one, 0.12),
        (document_two, 0.34),
    ]
    vector_store = chroma.ChromaVectorStore()

    result = await vector_store.similarity_search([0.9, 0.8], top_k=2)

    assert result == [
        VectorSearchResult(
            id="doc-1:0",
            text="alpha text",
            metadata=document_one.metadata,
            distance=0.12,
        ),
        VectorSearchResult(
            id="doc-2:1",
            text="beta text",
            metadata=document_two.metadata,
            distance=0.34,
        ),
    ]
    store.similarity_search_by_vector_with_relevance_scores.assert_called_once_with(
        embedding=[0.9, 0.8],
        k=2,
    )


@pytest.mark.asyncio
async def test_similarity_search_rejects_non_positive_top_k(fake_chroma):
    _, store = fake_chroma
    vector_store = chroma.ChromaVectorStore()

    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        await vector_store.similarity_search([0.1], top_k=0)

    store.similarity_search_by_vector_with_relevance_scores.assert_not_called()


@pytest.mark.asyncio
async def test_similarity_search_propagates_chroma_error(fake_chroma):
    _, store = fake_chroma
    store.similarity_search_by_vector_with_relevance_scores.side_effect = RuntimeError(
        "Chroma failure"
    )
    vector_store = chroma.ChromaVectorStore()

    with pytest.raises(RuntimeError, match="Chroma failure"):
        await vector_store.similarity_search([0.1], top_k=1)
