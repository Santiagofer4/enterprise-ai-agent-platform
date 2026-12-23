
import asyncio
from typing import Any

from langchain_chroma import Chroma

from app.services.document_service import ProcessedChunk
from app.vectorstores.base import VectorSearchResult, VectorStore


class ChromaVectorStore(VectorStore):
    """Chroma implementation of the vector store contract."""

    def __init__(
        self,
        persist_directory: str = "./data/chroma",
        collection_name: str = "documents",
    ) -> None:
        """Initialize the persistent Chroma collection."""

        self._store = Chroma(
            collection_name=collection_name,
            persist_directory=persist_directory,
        )



    async def add_chunks(
        self,
        document_id: str,
        chunks: list[ProcessedChunk],
    ) -> list[str]:
        """Persist chunks and their pre-generated embeddings."""

        if not chunks:
            return []

        ids = [
            f"{document_id}:{chunk.index}"
            for chunk in chunks
        ]

        texts = [
            chunk.text
            for chunk in chunks
        ]

        embeddings = [
            chunk.embedding
            for chunk in chunks
        ]

        metadatas: list[dict[str, Any]] = [
            {
                "document_id": document_id,
                "chunk_index": chunk.index,
                "chunk_id": chunk_id,
            }
            for chunk, chunk_id in zip(chunks, ids)
        ]

        await asyncio.to_thread(
            self._store.add_texts,
            texts=texts,
            metadatas=metadatas,
            ids=ids,
            embeddings=embeddings,
        )

        return ids



    async def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[VectorSearchResult]:
        """Retrieve the closest chunks to a query embedding."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        results = await asyncio.to_thread(
            self._store.similarity_search_by_vector_with_relevance_scores,
            embedding=query_embedding,
            k=top_k,
        )

        return [
            VectorSearchResult(
                id=document.metadata["chunk_id"],
                text=document.page_content,
                metadata=document.metadata,
                distance=float(distance),
            )
            for document, distance in results
        ]
