
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.llm.errors import (
    LLMAPIError,
    LLMConnectionError,
    LLMTimeoutError,
)
from app.llm.providers.ollama import OllamaProvider
from app.llm.schemas import LLMResponse, LLMUsage
from app.llm.providers.base import LLMProvider

router = APIRouter(prefix="/api/v1/ai", tags=["AI"])

def get_llm_provider() -> LLMProvider:
    return OllamaProvider()


class GenerateRequest(BaseModel):
    prompt: str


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
        result: LLMResponse = await provider.generate(request.prompt)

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
