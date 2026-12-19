
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.llm.providers.ollama import OllamaProvider
from app.llm.schemas import LLMResponse, LLMUsage

router = APIRouter(prefix="/api/v1/ai", tags=["AI"])

provider = OllamaProvider()


class GenerateRequest(BaseModel):
    prompt: str


class GenerateResponse(BaseModel):
    model: str
    response: str
    provider: str
    usage: LLMUsage
    latency_ms: float


@router.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):

    try:
        result: LLMResponse = await provider.generate(request.prompt)

        return GenerateResponse(
            model=result.model,
            response=result.content,
            provider=result.provider,
            usage=result.usage,
            latency_ms=result.latency_ms,
        )

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="LLM provider error",
        )
