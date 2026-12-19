
import time

import httpx

from app.core.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from app.llm.schemas import LLMResponse, LLMUsage


class OllamaProvider:

    async def generate(self, prompt: str) -> LLMResponse:
        url = f"{OLLAMA_BASE_URL}/api/generate"

        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
        }

        start_time = time.perf_counter()

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            result = response.json()

        latency_ms = (time.perf_counter() - start_time) * 1000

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
