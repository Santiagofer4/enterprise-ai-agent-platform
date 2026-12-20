
from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.llm.errors import (
    LLMAPIError,
    LLMConnectionError,
    LLMTimeoutError,
)
from app.api.routes.ai import get_llm_provider
from app.llm.schemas import LLMRequest, LLMResponse, LLMUsage

class FakeProvider:

    def __init__(self):
        self.last_request = None

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.last_request = request

        return LLMResponse(
            content=f"Fake response to: {request.prompt}",
            model="fake-model",
            provider="fake",
            usage=LLMUsage(
                prompt_tokens=10,
                completion_tokens=20,
                total_tokens=30,
            ),
            latency_ms=100.0,
        )


class FakeStructuredOutputProvider:

    def __init__(self, content):
        self.content = content
        self.last_request = None

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.last_request = request

        return LLMResponse(
            content=self.content,
            model="fake-model",
            provider="fake",
            usage=LLMUsage(
                prompt_tokens=10,
                completion_tokens=20,
                total_tokens=30,
            ),
            latency_ms=100.0,
        )


def override_get_llm_provider():
    return FakeProvider()


def test_generate_endpoint_with_fake_provider():
    app.dependency_overrides[get_llm_provider] = (
        override_get_llm_provider
    )

    try:
        client = TestClient(app)

        response = client.post(
            "/api/v1/ai/generate",
            json={"prompt": "Explain AI agents"},
        )

        assert response.status_code == 200

        data = response.json()

        assert data["response"] == (
            "Fake response to: Explain AI agents"
        )
        assert data["model"] == "fake-model"
        assert data["provider"] == "fake"
        assert data["usage"]["prompt_tokens"] == 10
        assert data["usage"]["completion_tokens"] == 20
        assert data["usage"]["total_tokens"] == 30
        assert data["latency_ms"] == 100.0

    finally:
        app.dependency_overrides.pop(
            get_llm_provider,
            None,
        )



class FakeErrorProvider:

    def __init__(self, error):
        self.error = error

    async def generate(self, prompt: str) -> LLMResponse:
        raise self.error


@pytest.mark.parametrize(
    "error_class, expected_status",
    [
        (LLMConnectionError, 503),
        (LLMTimeoutError, 504),
        (LLMAPIError, 502),
    ],
)
def test_generate_endpoint_handles_provider_errors(
    error_class,
    expected_status,
):
    def override_get_llm_provider():
        return FakeErrorProvider(
            error_class("Simulated provider error")
        )

    app.dependency_overrides[get_llm_provider] = (
        override_get_llm_provider
    )

    try:
        client = TestClient(app)

        response = client.post(
            "/api/v1/ai/generate",
            json={"prompt": "Explain AI agents"},
        )

        assert response.status_code == expected_status

    finally:
        app.dependency_overrides.pop(
            get_llm_provider,
            None,
        )



def test_generate_endpoint_passes_output_schema_to_provider():
    fake_provider = FakeStructuredOutputProvider(
        '{"category": "billing"}'
    )

    def override_get_llm_provider():
        return fake_provider

    app.dependency_overrides[get_llm_provider] = (
        override_get_llm_provider
    )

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

    try:
        client = TestClient(app)

        response = client.post(
            "/api/v1/ai/generate",
            json={
                "prompt": "Classify this ticket",
                "output_schema": output_schema,
            },
        )

        assert response.status_code == 200
        assert fake_provider.last_request is not None
        assert (
            fake_provider.last_request.output_schema
            == output_schema
        )

    finally:
        app.dependency_overrides.pop(
            get_llm_provider,
            None,
        )



def test_generate_endpoint_returns_valid_structured_output():
    output_schema = {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "enum": ["billing", "account"],
            },
            "priority": {
                "type": "string",
                "enum": ["low", "high"],
            },
        },
        "required": ["category", "priority"],
    }

    structured_content = (
        '{"category": "billing", "priority": "high"}'
    )

    fake_provider = FakeStructuredOutputProvider(
        structured_content
    )

    def override_get_llm_provider():
        return fake_provider

    app.dependency_overrides[get_llm_provider] = (
        override_get_llm_provider
    )

    try:
        client = TestClient(app)

        response = client.post(
            "/api/v1/ai/generate",
            json={
                "prompt": "Classify this ticket",
                "output_schema": output_schema,
            },
        )

        assert response.status_code == 200

        data = response.json()

        assert data["response"] == {
            "category": "billing",
            "priority": "high",
        }

        assert isinstance(data["response"], dict)

    finally:
        app.dependency_overrides.pop(
            get_llm_provider,
            None,
        )



def test_generate_endpoint_rejects_invalid_schema():
    fake_provider = FakeStructuredOutputProvider("{}")

    def override_get_llm_provider():
        return fake_provider

    app.dependency_overrides[get_llm_provider] = (
        override_get_llm_provider
    )

    try:
        client = TestClient(app)

        response = client.post(
            "/api/v1/ai/generate",
            json={
                "prompt": "Classify this ticket",
                "output_schema": {
                    "type": "invalid_type",
                },
            },
        )

        assert response.status_code == 400
        assert response.json()["detail"] == (
            "Invalid JSON Schema provided"
        )

        assert fake_provider.last_request is None

    finally:
        app.dependency_overrides.pop(
            get_llm_provider,
            None,
        )



def test_generate_endpoint_rejects_invalid_structured_output():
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

    fake_provider = FakeStructuredOutputProvider(
        '{"category": "sales"}'
    )

    def override_get_llm_provider():
        return fake_provider

    app.dependency_overrides[get_llm_provider] = (
        override_get_llm_provider
    )

    try:
        client = TestClient(app)

        response = client.post(
            "/api/v1/ai/generate",
            json={
                "prompt": "Classify this ticket",
                "output_schema": output_schema,
            },
        )

        assert response.status_code == 502
        assert response.json()["detail"] == (
            "LLM returned invalid structured output"
        )

    finally:
        app.dependency_overrides.pop(
            get_llm_provider,
            None,
        )
