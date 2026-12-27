
import pytest

from app.llm.schemas import LLMResponse, LLMUsage
from app.services.ai_service import AIServiceResult
from app.services.rag_service import RAGService
from app.vectorstores.base import VectorSearchResult


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeSearchService:
    """Fake SearchService for unit testing."""

    def __init__(self, sources: list[VectorSearchResult]):
        self.sources = sources
        self.last_query = None
        self.last_top_k = None
        self.call_count = 0

    async def search(
        self,
        *,
        query: str,
        top_k: int,
    ) -> list[VectorSearchResult]:
        self.last_query = query
        self.last_top_k = top_k
        self.call_count += 1

        return self.sources


class FakeAIService:
    """Fake AIService for unit testing."""

    def __init__(self, content: str):
        self.content = content
        self.last_request = None
        self.call_count = 0

    async def generate_from_template(
        self,
        **kwargs,
    ) -> AIServiceResult:
        self.last_request = kwargs
        self.call_count += 1

        llm_response = LLMResponse(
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

        return AIServiceResult(
            llm_response=llm_response,
            response_content=self.content,
        )


@pytest.fixture
def sample_source() -> VectorSearchResult:
    return VectorSearchResult(
        id="document-1:0",
        text="The SearchService performs semantic search.",
        metadata={
            "document_id": "document-1",
            "chunk_index": 0,
        },
        distance=0.25,
    )


@pytest.mark.anyio
async def test_generate_with_context(sample_source):
    search_service = FakeSearchService(
        sources=[sample_source],
    )
    ai_service = FakeAIService(
        content="The SearchService performs semantic search.",
    )

    rag_service = RAGService(
        search_service=search_service,
        ai_service=ai_service,
    )

    result = await rag_service.generate(
        query="What does the SearchService do?",
        top_k=3,
        temperature=0.25,
        max_tokens=128,
    )

    assert result.answer == (
        "The SearchService performs semantic search."
    )
    assert result.sources == [sample_source]
    assert result.has_context is True

    assert search_service.last_query == (
        "What does the SearchService do?"
    )
    assert search_service.last_top_k == 3
    assert search_service.call_count == 1

    assert ai_service.call_count == 1
    assert ai_service.last_request is not None

    assert ai_service.last_request["template_name"] == "rag_qa"
    assert ai_service.last_request["version"] == "1.3.0"
    assert ai_service.last_request["temperature"] == 0.25
    assert ai_service.last_request["max_tokens"] == 128
    assert ai_service.last_request["output_schema"] is None

    user_variables = ai_service.last_request["user_variables"]

    assert user_variables["query"] == (
        "What does the SearchService do?"
    )
    assert "The SearchService performs semantic search." in (
        user_variables["context"]
    )
    assert "document-1" in user_variables["context"]
    assert "Chunk: 0" in user_variables["context"]


@pytest.mark.anyio
async def test_generate_without_sources():
    search_service = FakeSearchService(sources=[])
    ai_service = FakeAIService(content="Unexpected answer")

    rag_service = RAGService(
        search_service=search_service,
        ai_service=ai_service,
    )

    result = await rag_service.generate(
        query="What does the SearchService do?",
        top_k=5,
    )

    assert result.answer is None
    assert result.sources == []
    assert result.has_context is False

    assert search_service.call_count == 1
    assert ai_service.call_count == 0


@pytest.mark.anyio
async def test_generate_when_llm_abstains(sample_source):
    abstention_message = (
        "I cannot answer this question based on the provided context."
    )

    search_service = FakeSearchService(
        sources=[sample_source],
    )
    ai_service = FakeAIService(
        content=abstention_message,
    )

    rag_service = RAGService(
        search_service=search_service,
        ai_service=ai_service,
    )

    result = await rag_service.generate(
        query="What is the platform's annual revenue?",
        top_k=5,
    )

    assert result.answer == abstention_message
    assert result.sources == [sample_source]
    assert result.has_context is True

    assert search_service.call_count == 1
    assert ai_service.call_count == 1
