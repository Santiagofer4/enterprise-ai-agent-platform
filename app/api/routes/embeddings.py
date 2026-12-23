
from functools import lru_cache

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.core.config import EMBEDDING_MODEL
from app.embeddings.providers.base import EmbeddingProvider
from app.embeddings.providers.huggingface import HuggingFaceEmbeddingProvider
from app.embeddings.embedding_service import EmbeddingService


router = APIRouter(
    prefix="/api/v1/embeddings",
    tags=["Embeddings"],
)


@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
    """Create and cache the embedding provider.

    The model is loaded once per application process and reused
    across requests.
    """
    return HuggingFaceEmbeddingProvider(
        model_name=EMBEDDING_MODEL,
    )


def get_embedding_service(
    provider: EmbeddingProvider = Depends(get_embedding_provider),
) -> EmbeddingService:
    """Create the embedding service with its provider dependency."""
    return EmbeddingService(provider=provider)


class EmbedDocumentsRequest(BaseModel):
    """Request schema for generating document embeddings."""

    texts: list[str] = Field(min_length=1)


class EmbedDocumentsResponse(BaseModel):
    """Response schema containing document embeddings."""

    embeddings: list[list[float]]
    embedding_dimension: int


class EmbedQueryRequest(BaseModel):
    """Request schema for generating a query embedding."""

    text: str = Field(min_length=1)


class EmbedQueryResponse(BaseModel):
    """Response schema containing a query embedding."""

    embedding: list[float]
    embedding_dimension: int


@router.post(
    "/documents",
    response_model=EmbedDocumentsResponse,
)
async def embed_documents(
    request: EmbedDocumentsRequest,
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> EmbedDocumentsResponse:
    """Generate embeddings for multiple documents."""

    embeddings = await embedding_service.embed_documents(request.texts)

    return EmbedDocumentsResponse(
        embeddings=embeddings,
        embedding_dimension=len(embeddings[0]),
    )


@router.post(
    "/query",
    response_model=EmbedQueryResponse,
)
async def embed_query(
    request: EmbedQueryRequest,
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> EmbedQueryResponse:
    """Generate an embedding for a single search query."""

    embedding = await embedding_service.embed_query(request.text)

    return EmbedQueryResponse(
        embedding=embedding,
        embedding_dimension=len(embedding),
    )
