
from app.embeddings.providers.base import EmbeddingProvider


class EmbeddingService:
    """Application service responsible for generating text embeddings."""

    def __init__(self, provider: EmbeddingProvider) -> None:
        """Initialize the service with an embedding provider.
        """
        self._provider = provider

    async def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate embeddings for multiple documents.

        Delegates the embedding operation to the configured provider.
        Returns one vector per document.
        """
        return await self._provider.embed_documents(texts)

    async def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """Generate an embedding for a search query.

        Delegates the embedding operation to the configured provider.
        Returns a single vector.
        """
        return await self._provider.embed_query(text)
