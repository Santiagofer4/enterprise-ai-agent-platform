
from dataclasses import dataclass
from typing import Any, Dict, Optional

from app.core.config import DEFAULT_SYSTEM_PROMPT
from app.llm.providers.base import LLMProvider
from app.llm.schemas import LLMRequest, LLMResponse
from app.llm.validation import (
    validate_json_schema,
    validate_structured_output,
)
from app.prompts.prompt_registry import build_prompts


class AIServiceValidationError(ValueError):
    """Raised when the AI generation request is invalid."""


@dataclass
class AIServiceResult:
    """Represents the result returned by the AI service."""

    llm_response: LLMResponse
    response_content: Any


class AIService:
    """Orchestrates prompt construction and LLM generation."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    async def generate_direct(
        self,
        *,
        prompt: str,
        temperature: float,
        max_tokens: int,
        output_schema: Optional[Dict[str, Any]],
    ) -> AIServiceResult:
        """Generates a response using the application system prompt."""

        return await self._generate(
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            output_schema=output_schema,
        )

    async def generate_from_template(
        self,
        *,
        template_name: str,
        version: str,
        system_variables: Dict[str, str],
        user_variables: Dict[str, str],
        temperature: float,
        max_tokens: int,
        output_schema: Optional[Dict[str, Any]],
    ) -> AIServiceResult:
        """Generates a response using a registered prompt template."""

        try:
            system_prompt, prompt = build_prompts(
                template_name=template_name,
                version=version,
                system_variables=system_variables,
                user_variables=user_variables,
            )
        except ValueError as exc:
            raise AIServiceValidationError(str(exc)) from exc

        return await self._generate(
            system_prompt=system_prompt,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            output_schema=output_schema,
        )

    async def _generate(
        self,
        *,
        system_prompt: Optional[str],
        prompt: str,
        temperature: float,
        max_tokens: int,
        output_schema: Optional[Dict[str, Any]],
    ) -> AIServiceResult:
        """Handles the shared LLM generation workflow."""

        # Validate the output schema before calling the LLM.
        if output_schema is not None:
            validate_json_schema(output_schema)

        # Build the provider request.
        llm_request = LLMRequest(
            system_prompt=system_prompt,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            output_schema=output_schema,
        )

        # Generate the response using the configured provider.
        llm_response: LLMResponse = await self.provider.generate(
            llm_request
        )

        response_content: Any = llm_response.content

        # Parse and validate structured responses.
        if output_schema is not None:
            response_content = validate_structured_output(
                llm_response.content,
                output_schema,
            )

        return AIServiceResult(
            llm_response=llm_response,
            response_content=response_content,
        )
