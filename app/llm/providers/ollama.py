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
        url = f"{OLLAMA_BASE_URL}/api/generate"

        payload = {
            "model": OLLAMA_MODEL,
            "prompt": request.prompt,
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

        # Calcula el tiempo total de la petición en milisegundos
        latency_ms = (time.perf_counter() - start_time) * 1000


        # --- Velocidad de generación de respuesta (Decode) ---
        # Cantidad de tokens generados
        eval_count = result["eval_count"]

        # Convierte el tiempo de generación de nanosegundos a segundos
        eval_duration_seconds = result["eval_duration"] / 1_000_000_000

        # Calcula los tokens generados por segundo
        tokens_per_second = (
            eval_count / eval_duration_seconds
            if eval_duration_seconds > 0
            else 0.0
        )


        # --- Velocidad de procesamiento del prompt (Prefill) ---
        # Cantidad de tokens de entrada procesados
        prompt_eval_count = result["prompt_eval_count"]

        # Convierte el tiempo de procesamiento a segundos
        prompt_eval_duration_seconds = (
            result["prompt_eval_duration"] / 1_000_000_000
        )

        # Calcula los tokens de entrada procesados por segundo
        prompt_tokens_per_second = (
            prompt_eval_count / prompt_eval_duration_seconds
            if prompt_eval_duration_seconds > 0
            else 0.0
        )

        # --- Registro de métricas ---
        # Registra el rendimiento de la petición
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
            prompt_tokens=result["prompt_eval_count"],
            completion_tokens=result["eval_count"],
            total_tokens=(
                result["prompt_eval_count"] + result["eval_count"]
            ),
        )

        return LLMResponse(
            content=result["response"],
            model=result["model"],
            provider="ollama",
            usage=usage,
            latency_ms=latency_ms,
        )
