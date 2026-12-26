from dataclasses import dataclass
from pathlib import Path

from app.documents.chunker import DocumentChunker
from app.documents.loaders.file_document_loader import FileDocumentLoader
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
        file_loader: FileDocumentLoader | None = None,
    ) -> None:
        self._chunker = chunker
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._file_loader = file_loader or FileDocumentLoader()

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

    async def ingest_file(
        self,
        document_id: str,
        file_path: str | Path,
    ) -> list[str]:
        """Extract text from a file and ingest it into the vector store."""

        text = self._file_loader.load(file_path)

        return await self.ingest_document(
            document_id=document_id,
            text=text,
        )