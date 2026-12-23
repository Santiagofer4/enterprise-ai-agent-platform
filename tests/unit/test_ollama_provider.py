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
      

class FakeSuccessAsyncClient:

    def __init__(self, response):
        self.post = AsyncMock(return_value=response)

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
        

def test_ollama_provider_sends_output_schema(monkeypatch):
    output_schema = {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "enum": ["billing", "account"],
            },
        },
        "required": ["category"],
    }

    mock_response = Mock()
    mock_response.raise_for_status = Mock()
    mock_response.json.return_value = {
        "model": "qwen2.5:1.5b",
        "message": {
            "role": "assistant",
            "content": '{"category": "billing"}',
        },
        "prompt_eval_count": 10,
        "eval_count": 5,
        "eval_duration": 1_000_000_000,
        "prompt_eval_duration": 500_000_000,
    }

    fake_client = FakeSuccessAsyncClient(mock_response)

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: fake_client,
    )

    provider = OllamaProvider()

    request = LLMRequest(
        prompt="Classify this ticket.",
        output_schema=output_schema,
    )

    result = asyncio.run(provider.generate(request))

    sent_payload = fake_client.post.call_args.kwargs["json"]

    assert sent_payload["format"] == output_schema
    assert result.content == '{"category": "billing"}'
    assert result.provider == "ollama"
