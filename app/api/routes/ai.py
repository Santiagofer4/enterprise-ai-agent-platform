
from fastapi import APIRouter, Depends, HTTPException
from typing import Dict, Optional

from pydantic import BaseModel

from app.core.config import (
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_LLM_MAX_TOKENS,
)
from app.llm.errors import (
    LLMAPIError,
    LLMConnectionError,
    LLMTimeoutError,
)
from app.llm.providers.base import LLMProvider
from app.llm.providers.ollama import OllamaProvider
from app.llm.schemas import LLMRequest, LLMResponse, LLMUsage


router = APIRouter(prefix="/api/v1/ai", tags=["AI"])


def get_llm_provider() -> LLMProvider:
    return OllamaProvider()


class GenerateRequest(BaseModel):
    prompt: str
    temperature: float = DEFAULT_LLM_TEMPERATURE
    max_tokens: int = DEFAULT_LLM_MAX_TOKENS
    output_schema: Optional[Dict] = None


class GenerateResponse(BaseModel):
    model: str
    response: str
    provider: str
    usage: LLMUsage
    latency_ms: float


@router.post("/generate", response_model=GenerateResponse)
async def generate(
    request: GenerateRequest,
    provider: LLMProvider = Depends(get_llm_provider),
):
    try:
        llm_request = LLMRequest(
            prompt=request.prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            output_schema=request.output_schema,
        )
        result: LLMResponse = await provider.generate(llm_request)

        return GenerateResponse(
            model=result.model,
            response=result.content,
            provider=result.provider,
            usage=result.usage,
            latency_ms=result.latency_ms,
        )

    except LLMConnectionError:
        raise HTTPException(
            status_code=503,
            detail="LLM provider is unavailable",
        )

    except LLMTimeoutError:
        raise HTTPException(
            status_code=504,
            detail="LLM provider request timed out",
        )

    except LLMAPIError:
        raise HTTPException(
            status_code=502,
            detail="LLM provider returned an error",
        )
