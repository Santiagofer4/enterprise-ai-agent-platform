
from app.embeddings.embedding_service import EmbeddingService
from app.vectorstores.base import VectorSearchResult, VectorStore


class SearchService:
    """Coordinates semantic search across stored document chunks."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ) -> None:
        """Initialize the service with its dependencies."""

        self._embedding_service = embedding_service
        self._vector_store = vector_store

    async def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[VectorSearchResult]:
        """Generate a query embedding and retrieve similar chunks."""

        if not query.strip():
            raise ValueError("query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_embedding = await self._embedding_service.embed_query(
            query
        )

        return await self._vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=top_k,
        )
