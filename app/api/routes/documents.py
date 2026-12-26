
import tempfile
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.api.routes.embeddings import get_embedding_service
from app.embeddings.embedding_service import EmbeddingService
from app.documents.chunker import DocumentChunker
from app.documents.loaders.base import (
    DocumentLoaderError,
    PDFWithoutTextError,
    UnsupportedFileError,
)
from app.services.document_service import DocumentService
from app.vectorstores.chroma import ChromaVectorStore


router = APIRouter(
    prefix="/api/v1/documents",
    tags=["Documents"],
)


@lru_cache
def get_vector_store() -> ChromaVectorStore:
    """Create and cache the persistent Chroma vector store."""

    return ChromaVectorStore(
        persist_directory="./data/chroma",
        collection_name="documents",
    )


def get_document_service(
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> DocumentService:
    """Create the document service with its dependencies."""

    return DocumentService(
        chunker=DocumentChunker(),
        embedding_service=embedding_service,
        vector_store=vector_store,
    )


class UploadFileResponse(BaseModel):
    """Response schema containing the uploaded document information."""

    document_id: str
    filename: str
    chunk_ids: list[str]
    total_chunks: int


@router.post(
    "/uploadFile",
    response_model=UploadFileResponse,
)
async def upload_file(
    file: UploadFile = File(...),
    document_service: DocumentService = Depends(get_document_service),
) -> UploadFileResponse:
    """Upload a TXT or PDF file and ingest its content."""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename must be provided.",
        )

    file_path: Path | None = None

    try:
        suffix = Path(file.filename).suffix.lower()

        if suffix not in {".txt", ".pdf"}:
            raise HTTPException(
                status_code=415,
                detail="Only TXT and PDF files are supported.",
            )

        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as temporary_file:
            temporary_file.write(content)
            file_path = Path(temporary_file.name)

        document_id = uuid4().hex

        chunk_ids = await document_service.ingest_file(
            document_id=document_id,
            file_path=file_path,
        )

        return UploadFileResponse(
            document_id=document_id,
            filename=file.filename,
            chunk_ids=chunk_ids,
            total_chunks=len(chunk_ids),
        )

    except UnsupportedFileError as exc:
        raise HTTPException(
            status_code=415,
            detail=str(exc),
        ) from exc

    except PDFWithoutTextError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except DocumentLoaderError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    finally:
        if file_path is not None:
            file_path.unlink(missing_ok=True)

        await file.close()
