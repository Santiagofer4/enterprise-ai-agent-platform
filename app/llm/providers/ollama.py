
import logging
import time

import httpx

from app.core.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT,
)
from app.llm.errors import (
    LLMAPIError,
    LLMConnectionError,
    LLMTimeoutError,
)
from app.llm.schemas import LLMRequest, LLMResponse, LLMUsage

logger = logging.getLogger(__name__)


class OllamaProvider:

    async def generate(self, request: LLMRequest) -> LLMResponse:
        url = f"{OLLAMA_BASE_URL}/api/chat"

        messages = []

        if request.system_prompt:
            messages.append({
                "role": "system",
                "content": request.system_prompt,
            })

        messages.append({
            "role": "user",
            "content": request.prompt,
        })

        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }

        if request.output_schema is not None:
            payload["format"] = request.output_schema

        start_time = time.perf_counter()

        try:
            async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                result = response.json()

        except httpx.TimeoutException as exc:
            logger.warning("Ollama request timed out")
            raise LLMTimeoutError(
                "Ollama request timed out"
            ) from exc

        except httpx.ConnectError as exc:
            logger.warning("Could not connect to Ollama")
            raise LLMConnectionError(
                "Could not connect to Ollama"
            ) from exc

        except httpx.HTTPStatusError as exc:
            logger.warning(
                "Ollama returned HTTP %s",
                exc.response.status_code,
            )
            raise LLMAPIError(
                f"Ollama returned HTTP {exc.response.status_code}"
            ) from exc

        # Calculates the total request time in milliseconds
        latency_ms = (time.perf_counter() - start_time) * 1000

        # --- Response generation speed (Decode) ---
        # Number of generated tokens
        eval_count = result["eval_count"]

        # Converts the generation time from nanoseconds to seconds
        eval_duration_seconds = result["eval_duration"] / 1_000_000_000

        # Calculates the number of generated tokens per second
        tokens_per_second = (
            eval_count / eval_duration_seconds
            if eval_duration_seconds > 0
            else 0.0
        )

        # --- Prompt processing speed (Prefill) ---
        # Number of input tokens processed
        prompt_eval_count = result["prompt_eval_count"]

        # Converts the prompt processing time from nanoseconds to seconds
        prompt_eval_duration_seconds = (
            result["prompt_eval_duration"] / 1_000_000_000
        )

        # Calculates the number of input tokens processed per second
        prompt_tokens_per_second = (
            prompt_eval_count / prompt_eval_duration_seconds
            if prompt_eval_duration_seconds > 0
            else 0.0
        )

        # --- Metrics logging ---
        # Logs the request performance
        logger.info(
            "Ollama generation completed | "
            "model=%s | latency_ms=%.2f | "
            "prompt_tokens_per_second=%.2f | "
            "tokens_per_second=%.2f",
            result["model"],
            latency_ms,
            prompt_tokens_per_second,
            tokens_per_second,
        )

        usage = LLMUsage(
            prompt_tokens=prompt_eval_count,
            completion_tokens=eval_count,
            total_tokens=prompt_eval_count + eval_count,
        )

        return LLMResponse(
            content=result["message"]["content"],
            model=result["model"],
            provider="ollama",
            usage=usage,
            latency_ms=latency_ms,
        )
