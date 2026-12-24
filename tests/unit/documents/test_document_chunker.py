
import pytest

from app.documents.chunker import DocumentChunker


def test_chunk_returns_empty_list_for_empty_text():
    chunker = DocumentChunker(chunk_size=20, chunk_overlap=5)

    assert chunker.chunk("") == []


def test_chunk_returns_empty_list_for_whitespace():
    chunker = DocumentChunker(chunk_size=20, chunk_overlap=5)

    assert chunker.chunk("   \n\t  ") == []


def test_chunk_returns_single_chunk_for_short_text():
    chunker = DocumentChunker(chunk_size=50, chunk_overlap=10)
    text = "This is a short document."

    assert chunker.chunk(text) == [text]


def test_chunk_splits_long_text():
    chunker = DocumentChunker(chunk_size=30, chunk_overlap=5)
    text = (
        "First sentence has several words. "
        "Second sentence has several words. "
        "Third sentence has several words."
    )

    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    assert "".join(chunks).replace(" ", "") != ""
    assert all(chunk.strip() for chunk in chunks)


def test_chunk_respects_configured_chunk_size():
    chunk_size = 35
    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=5)
    text = " ".join(["word"] * 40)

    chunks = chunker.chunk(text)

    assert all(len(chunk) <= chunk_size for chunk in chunks)


def test_chunk_preserves_word_boundaries_when_possible():
    chunker = DocumentChunker(chunk_size=25, chunk_overlap=3)
    text = "alpha beta gamma delta epsilon zeta eta theta"

    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    assert all(not chunk.startswith(" ") for chunk in chunks)
    assert all(not chunk.endswith(" ") for chunk in chunks)


def test_chunk_has_overlap_between_adjacent_chunks():
    chunker = DocumentChunker(chunk_size=25, chunk_overlap=8)
    text = (
        "alpha beta gamma delta epsilon zeta "
        "eta theta iota kappa lambda"
    )

    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    assert any(
        set(chunks[index].split()) & set(chunks[index + 1].split())
        for index in range(len(chunks) - 1)
    )


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_chunker_rejects_non_positive_chunk_size(chunk_size):
    with pytest.raises(
        ValueError,
        match="chunk_size must be greater than zero",
    ):
        DocumentChunker(chunk_size=chunk_size)


@pytest.mark.parametrize("chunk_overlap", [-1, -10])
def test_chunker_rejects_negative_chunk_overlap(chunk_overlap):
    with pytest.raises(
        ValueError,
        match="chunk_overlap cannot be negative",
    ):
        DocumentChunker(chunk_size=10, chunk_overlap=chunk_overlap)


def test_chunker_rejects_overlap_equal_to_chunk_size():
    with pytest.raises(
        ValueError,
        match="chunk_overlap must be smaller than chunk_size",
    ):
        DocumentChunker(chunk_size=10, chunk_overlap=10)


def test_chunker_rejects_overlap_greater_than_chunk_size():
    with pytest.raises(
        ValueError,
        match="chunk_overlap must be smaller than chunk_size",
    ):
        DocumentChunker(chunk_size=10, chunk_overlap=11)
