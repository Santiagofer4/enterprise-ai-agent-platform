
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.api.routes.ai import get_ai_service
from app.api.routes.search import get_search_service
from app.core.config import (
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_TEMPERATURE,
)
from app.services.ai_service import AIService
from app.services.rag_service import RAGService
from app.services.search_service import SearchService


router = APIRouter(
    prefix="/api/v1/rag",
    tags=["RAG"],
)


# ============================================================
# SCHEMAS
# ============================================================


class RAGQueryRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, gt=0)
    temperature: float = DEFAULT_LLM_TEMPERATURE
    max_tokens: int = Field(default=DEFAULT_LLM_MAX_TOKENS, gt=0)


class RAGSourceResponse(BaseModel):
    id: str
    text: str
    metadata: dict[str, Any]
    distance: float


class RAGQueryResponse(BaseModel):
    query: str
    answer: str | None
    has_context: bool
    sources: list[RAGSourceResponse]


# ============================================================
# DEPENDENCIES
# ============================================================


def get_rag_service(
    search_service: SearchService = Depends(get_search_service),
    ai_service: AIService = Depends(get_ai_service),
) -> RAGService:
    return RAGService(
        search_service=search_service,
        ai_service=ai_service,
    )


# ============================================================
# ENDPOINTS
# ============================================================


@router.post("/query", response_model=RAGQueryResponse)
async def query_rag(
    request: RAGQueryRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> RAGQueryResponse:
    try:
        result = await rag_service.generate(
            query=request.query,
            top_k=request.top_k,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    sources = [
        RAGSourceResponse(
            id=source.id,
            text=source.text,
            metadata=source.metadata,
            distance=source.distance,
        )
        for source in result.sources
    ]

    return RAGQueryResponse(
        query=request.query,
        answer=result.answer,
        has_context=result.has_context,
        sources=sources,
    )
