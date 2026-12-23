
import json
from typing import Any, Awaitable, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from jsonschema import (
    SchemaError,
    ValidationError as JSONSchemaValidationError,
)
from pydantic import BaseModel, Field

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
from app.llm.schemas import LLMUsage
from app.services.ai_service import (
    AIService,
    AIServiceResult,
    AIServiceValidationError,
)


# Represents any valid JSON value.
JSONValue = (
    dict[str, Any]
    | list[Any]
    | str
    | int
    | float
    | bool
    | None
)

router = APIRouter(prefix="/api/v1/ai", tags=["AI"])


def get_llm_provider() -> LLMProvider:
    # Provides the LLM implementation through dependency injection.
    return OllamaProvider()


def get_ai_service(
    provider: LLMProvider = Depends(get_llm_provider),
) -> AIService:
    # Injects the configured provider into the AI service.
    return AIService(provider=provider)


class GenerateBaseRequest(BaseModel):
    """Contains the common generation parameters."""
    temperature: float = DEFAULT_LLM_TEMPERATURE
    max_tokens: int = DEFAULT_LLM_MAX_TOKENS
    output_schema: Optional[Dict[str, Any]] = None


class GenerateDirectRequest(GenerateBaseRequest):
    """Request schema for direct prompt generation."""
    system_prompt: Optional[str] = None
    prompt: str


class GenerateTemplateRequest(GenerateBaseRequest):
    """Request schema for template-based generation."""
    template_name: str
    version: str
    system_variables: Dict[str, str] = Field(default_factory=dict)
    user_variables: Dict[str, str] = Field(default_factory=dict)


class GenerateResponse(BaseModel):
    model: str
    response: JSONValue
    provider: str
    usage: LLMUsage
    latency_ms: float


async def _execute_generation(
    generation: Awaitable[AIServiceResult],
) -> GenerateResponse:
    """Executes generation and maps service/provider errors to HTTP errors."""

    try:
        result = await generation

        llm_response = result.llm_response

        return GenerateResponse(
            model=llm_response.model,
            response=result.response_content,
            provider=llm_response.provider,
            usage=llm_response.usage,
            latency_ms=llm_response.latency_ms,
        )

    # The client provided an invalid request for prompt generation.
    except AIServiceValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    # The client provided an invalid JSON Schema.
    except SchemaError:
        raise HTTPException(
            status_code=400,
            detail="Invalid JSON Schema provided",
        )

    # The LLM returned malformed or schema-invalid JSON.
    except (json.JSONDecodeError, JSONSchemaValidationError):
        raise HTTPException(
            status_code=502,
            detail="LLM returned invalid structured output",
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


@router.post("/generate", response_model=GenerateResponse)
async def generate_direct(
    request: GenerateDirectRequest,
    ai_service: AIService = Depends(get_ai_service),
):
    """Generates a response using directly provided prompts."""

    return await _execute_generation(
        ai_service.generate_direct(
            prompt=request.prompt,
            system_prompt=request.system_prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            output_schema=request.output_schema,
        )
    )


@router.post("/generate/template", response_model=GenerateResponse)
async def generate_from_template(
    request: GenerateTemplateRequest,
    ai_service: AIService = Depends(get_ai_service),
):
    """Generates a response using a registered prompt template."""

    return await _execute_generation(
        ai_service.generate_from_template(
            template_name=request.template_name,
            version=request.version,
            system_variables=request.system_variables,
            user_variables=request.user_variables,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            output_schema=request.output_schema,
        )
    )
