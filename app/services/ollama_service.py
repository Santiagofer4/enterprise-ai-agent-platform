import httpx

from app.core.config import OLLAMA_BASE_URL, OLLAMA_MODEL


async def generate_response(prompt: str) -> dict:

    url = f"{OLLAMA_BASE_URL}/api/generate"

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    async with httpx.AsyncClient(timeout=120.0) as client:

        response = await client.post(
            url,
            json=payload
        )

        response.raise_for_status()

        return response.json()