from unittest.mock import MagicMock

import pytest

from app.embeddings.providers import huggingface


@pytest.mark.asyncio
async def test_embed_documents_prefixes_passage_and_runs_embedding_in_thread(monkeypatch):
    embeddings_model = MagicMock()
    embeddings_model.embed_documents.return_value = [[0.1, 0.2], [0.3, 0.4]]
    constructor = MagicMock(return_value=embeddings_model)
    monkeypatch.setattr(huggingface, "HuggingFaceEmbeddings", constructor)

    async def fake_to_thread(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(huggingface.asyncio, "to_thread", fake_to_thread)

    provider = huggingface.HuggingFaceEmbeddingProvider(model_name="test-model")
    texts = ["first", "second"]

    result = await provider.embed_documents(texts)

    constructor.assert_called_once_with(
        model_name="test-model",
        encode_kwargs={"normalize_embeddings": True},
    )
    embeddings_model.embed_documents.assert_called_once_with(
        ["passage: first", "passage: second"]
    )
    assert result == [[0.1, 0.2], [0.3, 0.4]]


@pytest.mark.asyncio
async def test_embed_query_prefixes_query_and_runs_embedding_in_thread(monkeypatch):
    embeddings_model = MagicMock()
    embeddings_model.embed_query.return_value = [0.5, 0.6]
    monkeypatch.setattr(
        huggingface,
        "HuggingFaceEmbeddings",
        MagicMock(return_value=embeddings_model),
    )

    async def fake_to_thread(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(huggingface.asyncio, "to_thread", fake_to_thread)

    provider = huggingface.HuggingFaceEmbeddingProvider(model_name="test-model")
    result = await provider.embed_query("find related content")

    embeddings_model.embed_query.assert_called_once_with(
        "query: find related content"
    )
    assert result == [0.5, 0.6]


@pytest.mark.asyncio
async def test_embed_documents_propagates_model_error(monkeypatch):
    embeddings_model = MagicMock()
    embeddings_model.embed_documents.side_effect = RuntimeError("model failure")
    monkeypatch.setattr(
        huggingface,
        "HuggingFaceEmbeddings",
        MagicMock(return_value=embeddings_model),
    )

    async def fake_to_thread(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(huggingface.asyncio, "to_thread", fake_to_thread)

    provider = huggingface.HuggingFaceEmbeddingProvider(model_name="test-model")

    with pytest.raises(RuntimeError, match="model failure"):
        await provider.embed_documents(["text"])
