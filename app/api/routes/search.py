
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.api.routes.embeddings import get_embedding_service
from app.embeddings.embedding_service import EmbeddingService
from app.services.search_service import SearchService
from app.vectorstores.base import VectorSearchResult
from app.vectorstores.chroma import ChromaVectorStore


router = APIRouter(
    prefix="/api/v1/search",
    tags=["Search"],
)


@lru_cache
def get_vector_store() -> ChromaVectorStore:
    """Create and cache the persistent Chroma vector store."""

    return ChromaVectorStore(
        persist_directory="./data/chroma",
        collection_name="documents",
    )


def get_search_service(
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> SearchService:
    """Create the search service with its dependencies."""

    return SearchService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )


class SearchRequest(BaseModel):
    """Request schema for semantic search."""

    query: str = Field(min_length=1)
    top_k: int = Field(default=5, gt=0)


class SearchResultResponse(BaseModel):
    """Response schema representing a retrieved document chunk."""

    id: str
    text: str
    metadata: dict[str, Any]
    distance: float


class SearchResponse(BaseModel):
    """Response schema containing semantic search results."""

    query: str
    results: list[SearchResultResponse]
    total_results: int


@router.post(
    "",
    response_model=SearchResponse,
)
async def semantic_search(
    request: SearchRequest,
    search_service: SearchService = Depends(get_search_service),
) -> SearchResponse:
    """Retrieve semantically similar document chunks."""

    try:
        results: list[VectorSearchResult] = await search_service.search(
            query=request.query,
            top_k=request.top_k,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    return SearchResponse(
        query=request.query,
        results=[
            SearchResultResponse(
                id=result.id,
                text=result.text,
                metadata=result.metadata,
                distance=result.distance,
            )
            for result in results
        ],
        total_results=len(results),
    )
