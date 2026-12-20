
import json
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from jsonschema import (
    SchemaError,
    ValidationError as JSONSchemaValidationError,
)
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
from app.llm.validation import (
    validate_json_schema,
    validate_structured_output,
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


class GenerateRequest(BaseModel):
    prompt: str
    temperature: float = DEFAULT_LLM_TEMPERATURE
    max_tokens: int = DEFAULT_LLM_MAX_TOKENS
    output_schema: Optional[Dict] = None


class GenerateResponse(BaseModel):
    model: str
    response: JSONValue
    provider: str
    usage: LLMUsage
    latency_ms: float


@router.post("/generate", response_model=GenerateResponse)
async def generate(
    request: GenerateRequest,
    provider: LLMProvider = Depends(get_llm_provider),
):
    try:
        # Validate the schema before calling the LLM.
        if request.output_schema is not None:
            validate_json_schema(request.output_schema)

        llm_request = LLMRequest(
            prompt=request.prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            output_schema=request.output_schema,
        )

        result: LLMResponse = await provider.generate(llm_request)

        response_content: Any = result.content

        # Parse and validate structured responses.
        if request.output_schema is not None:
            response_content = validate_structured_output(
                result.content,
                request.output_schema,
            )

        return GenerateResponse(
            model=result.model,
            response=response_content,
            provider=result.provider,
            usage=result.usage,
            latency_ms=result.latency_ms,
        )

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
