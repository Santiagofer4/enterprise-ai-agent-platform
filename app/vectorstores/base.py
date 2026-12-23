
from dataclasses import dataclass
from typing import Any, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from app.services.document_service import ProcessedChunk


@dataclass
class VectorSearchResult:
    """Represents a document chunk retrieved from vector search."""

    id: str
    text: str
    metadata: dict[str, Any]
    distance: float


class VectorStore(Protocol):
    """Contract for a vector store implementation."""

    async def add_chunks(
        self,
        document_id: str,
        chunks: list["ProcessedChunk"],
    ) -> list[str]:
        """Persist document chunks and their embeddings.

        Returns the IDs assigned to the stored chunks.
        """
        ...

    async def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[VectorSearchResult]:
        """Retrieve the most similar chunks to a query embedding."""
        ...
