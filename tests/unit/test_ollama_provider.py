import asyncio
import httpx
import pytest

from unittest.mock import AsyncMock, Mock

from app.llm.errors import (
    LLMAPIError,
    LLMConnectionError,
    LLMTimeoutError,
)
from app.llm.providers.ollama import OllamaProvider
from app.llm.schemas import LLMRequest


class FakeAsyncClient:

    def __init__(self, error):
        self.post = AsyncMock(side_effect=error)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        pass


@pytest.mark.parametrize(
    "httpx_error, expected_error",
    [
        (
            httpx.TimeoutException("Request timed out"),
            LLMTimeoutError,
        ),
        (
            httpx.ConnectError("Connection failed"),
            LLMConnectionError,
        ),
        (
            httpx.HTTPStatusError(
                "Internal server error",
                request=httpx.Request("POST", "http://localhost:11434/api/generate"),
                response=httpx.Response(
                    500,
                    request=httpx.Request(
                        "POST",
                        "http://localhost:11434/api/generate",
                    ),
                ),
            ),
            LLMAPIError,
        ),
    ],
)
def test_ollama_provider_maps_httpx_errors(
    httpx_error,
    expected_error,
    monkeypatch,
):
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: FakeAsyncClient(httpx_error),
    )

    provider = OllamaProvider()

    with pytest.raises(expected_error):
        asyncio.run(
            provider.generate(
                LLMRequest(prompt="Explain AI agents")
            )
        )