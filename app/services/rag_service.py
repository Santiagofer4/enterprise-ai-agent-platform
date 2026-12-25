
from dataclasses import dataclass

from langchain_core.runnables import RunnableLambda

from app.core.config import (
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_TEMPERATURE,
)
from app.services.ai_service import AIService
from app.services.search_service import SearchService
from app.vectorstores.base import VectorSearchResult


@dataclass
class RAGServiceResult:
    """Represents the result of a RAG generation."""

    answer: str | None
    sources: list[VectorSearchResult]
    has_context: bool


class RAGService:
    """Orchestrates retrieval-augmented generation."""

    def __init__(
        self,
        search_service: SearchService,
        ai_service: AIService,
    ) -> None:
        """Initialize the service with its dependencies."""

        self._search_service = search_service
        self._ai_service = ai_service

    async def generate(
        self,
        *,
        query: str,
        top_k: int = 5,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
        max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
    ) -> RAGServiceResult:
        """Retrieve relevant chunks and generate an answer."""

        if not query.strip():
            raise ValueError("query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        sources = await self._search_service.search(
            query=query,
            top_k=top_k,
        )

        if not sources:
            return RAGServiceResult(
                answer=None,
                sources=[],
                has_context=False,
            )

        context = self._format_context(sources)

        async def invoke_ai(inputs: dict[str, str]):
            """Generate an answer using the registered RAG prompt."""

            return await self._ai_service.generate_from_template(
                template_name="rag_qa",
                version="1.0.0",
                system_variables={},
                user_variables={
                    "context": inputs["context"],
                    "query": inputs["query"],
                },
                temperature=temperature,
                max_tokens=max_tokens,
                output_schema=None,
            )

        rag_chain = RunnableLambda(invoke_ai)

        ai_result = await rag_chain.ainvoke(
            {
                "context": context,
                "query": query,
            }
        )

        return RAGServiceResult(
            answer=ai_result.llm_response.content,
            sources=sources,
            has_context=True,
        )

    @staticmethod
    def _format_context(
        sources: list[VectorSearchResult],
    ) -> str:
        """Format retrieved chunks into a context string."""

        formatted_chunks: list[str] = []

        for source in sources:
            document_id = source.metadata.get(
                "document_id",
                "unknown",
            )

            chunk_index = source.metadata.get(
                "chunk_index",
                "unknown",
            )

            formatted_chunks.append(
                (
                    f"[Source: {source.id} | "
                    f"Document: {document_id} | "
                    f"Chunk: {chunk_index}]\n"
                    f"{source.text}"
                )
            )

        return "\n\n---\n\n".join(formatted_chunks)
