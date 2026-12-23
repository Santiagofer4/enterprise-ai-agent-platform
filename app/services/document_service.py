
from dataclasses import dataclass

from app.documents.chunker import DocumentChunker
from app.embeddings.embedding_service import EmbeddingService
from app.vectorstores.base import VectorStore


@dataclass
class ProcessedChunk:
    """Represents a text chunk and its generated embedding."""

    index: int
    text: str
    embedding: list[float]


class DocumentService:
    """Coordinates document processing and vector storage."""

    def __init__(
        self,
        chunker: DocumentChunker,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ) -> None:
        self._chunker = chunker
        self._embedding_service = embedding_service
        self._vector_store = vector_store


    async def process_document(
        self,
        text: str,
    ) -> list[ProcessedChunk]:
        """Split a document and generate an embedding for each chunk."""

        chunks = self._chunker.chunk(text)

        if not chunks:
            return []

        embeddings = await self._embedding_service.embed_documents(chunks)

        return [
            ProcessedChunk(
                index=index,
                text=chunk,
                embedding=embedding,
            )
            for index, (chunk, embedding) in enumerate(
                zip(chunks, embeddings)
            )
        ]

    async def ingest_document(
        self,
        document_id: str,
        text: str,
    ) -> list[str]:
        """Process a document and persist its chunks in the vector store."""

        processed_chunks = await self.process_document(text)

        if not processed_chunks:
            return []

        return await self._vector_store.add_chunks(
            document_id=document_id,
            chunks=processed_chunks,
        )
