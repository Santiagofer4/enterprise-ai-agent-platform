
import asyncio

from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import EMBEDDING_MODEL


class HuggingFaceEmbeddingProvider:
    """Provides text embeddings using a Hugging Face model."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
    ) -> None:
        """Initialize the embedding model with the specified model name."""

        # Initialize the Hugging Face embedding model.
        # Embeddings are normalized to improve similarity comparisons.
        self._embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            encode_kwargs={"normalize_embeddings": True},
        )

    async def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate embeddings for a list of documents.

        Each document is prefixed with "passage:" as required by the E5 model.
        Returns one vector per document.
        """

        prefixed_texts = [f"passage: {text}" for text in texts]

        # Run the synchronous embedding operation in a separate thread.
        return await asyncio.to_thread(
            self._embeddings.embed_documents,
            prefixed_texts,
        )

    async def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """Generate an embedding for a search query.

        The query is prefixed with "query:" as required by the E5 model.
        Returns a single vector.
        """

        prefixed_text = f"query: {text}"

        # Run the synchronous embedding operation in a separate thread.
        return await asyncio.to_thread(
            self._embeddings.embed_query,
            prefixed_text,
        )
