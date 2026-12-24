from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.document_service import DocumentService, ProcessedChunk


@pytest.mark.asyncio
async def test_process_document_chunks_text_and_generates_embeddings():
    chunker = MagicMock()
    chunker.chunk.return_value = ["chunk one", "chunk two"]

    embedding_service = MagicMock()
    embedding_service.embed_documents = AsyncMock(
        return_value=[[0.1, 0.2], [0.3, 0.4]]
    )

    vector_store = MagicMock()
    service = DocumentService(chunker, embedding_service, vector_store)

    result = await service.process_document("full document")

    assert result == [
        ProcessedChunk(index=0, text="chunk one", embedding=[0.1, 0.2]),
        ProcessedChunk(index=1, text="chunk two", embedding=[0.3, 0.4]),
    ]
    chunker.chunk.assert_called_once_with("full document")
    embedding_service.embed_documents.assert_awaited_once_with(
        ["chunk one", "chunk two"]
    )


@pytest.mark.asyncio
async def test_process_document_returns_empty_when_chunker_returns_no_chunks():
    chunker = MagicMock()
    chunker.chunk.return_value = []

    embedding_service = MagicMock()
    embedding_service.embed_documents = AsyncMock()

    service = DocumentService(chunker, embedding_service, MagicMock())

    result = await service.process_document("blank document")

    assert result == []
    embedding_service.embed_documents.assert_not_awaited()


@pytest.mark.asyncio
async def test_ingest_document_persists_processed_chunks_and_returns_ids():
    chunker = MagicMock()
    chunker.chunk.return_value = ["chunk one", "chunk two"]

    embedding_service = MagicMock()
    embedding_service.embed_documents = AsyncMock(
        return_value=[[0.1], [0.2]]
    )

    vector_store = MagicMock()
    vector_store.add_chunks = AsyncMock(return_value=["doc-1:0", "doc-1:1"])

    service = DocumentService(chunker, embedding_service, vector_store)

    result = await service.ingest_document("doc-1", "document text")

    assert result == ["doc-1:0", "doc-1:1"]
    vector_store.add_chunks.assert_awaited_once_with(
        document_id="doc-1",
        chunks=[
            ProcessedChunk(index=0, text="chunk one", embedding=[0.1]),
            ProcessedChunk(index=1, text="chunk two", embedding=[0.2]),
        ],
    )


@pytest.mark.asyncio
async def test_ingest_document_does_not_call_vector_store_when_empty():
    chunker = MagicMock()
    chunker.chunk.return_value = []

    embedding_service = MagicMock()
    embedding_service.embed_documents = AsyncMock()

    vector_store = MagicMock()
    vector_store.add_chunks = AsyncMock()

    service = DocumentService(chunker, embedding_service, vector_store)

    result = await service.ingest_document("doc-empty", "   ")

    assert result == []
    embedding_service.embed_documents.assert_not_awaited()
    vector_store.add_chunks.assert_not_awaited()
