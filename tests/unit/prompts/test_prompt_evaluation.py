
import asyncio
from unittest.mock import AsyncMock, Mock

from app.llm.schemas import LLMResponse, LLMUsage
from app.prompts.evaluation import (
    EvaluationCase,
    EvaluationResult,
    EvaluationSummary,
    PromptEvaluator,
    PromptVersionComparator,
)
from app.prompts.templates import PromptTemplate


def create_llm_response(content: str) -> LLMResponse:
    return LLMResponse(
        content=content,
        model="test-model",
        provider="test-provider",
        usage=LLMUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
        latency_ms=1.0,
    )


def create_mock_provider(responses: list[str]) -> Mock:
    provider = Mock()
    provider.generate = AsyncMock(
        side_effect=[
            create_llm_response(content)
            for content in responses
        ]
    )

    return provider


# PromptEvaluator


def test_prompt_evaluator_returns_results_and_summary():
    template = PromptTemplate(
        template="Answer: {question}"
    )

    provider = create_mock_provider(
        responses=[
            "Paris",
            "London",
        ]
    )

    cases = [
        EvaluationCase(
            inputs={"question": "What is the capital of France?"},
            expected_output="Paris",
        ),
        EvaluationCase(
            inputs={"question": "What is the capital of England?"},
            expected_output="Berlin",
        ),
    ]

    results, summary = asyncio.run(
        PromptEvaluator(
            template=template,
            provider=provider,
        ).evaluate(cases)
    )

    assert results == [
        EvaluationResult(
            expected_output="Paris",
            actual_output="Paris",
            passed=True,
        ),
        EvaluationResult(
            expected_output="Berlin",
            actual_output="London",
            passed=False,
        ),
    ]

    assert summary == EvaluationSummary(
        total_cases=2,
        passed_cases=1,
        failed_cases=1,
        accuracy=50.0,
    )

    assert provider.generate.await_count == 2


def test_prompt_evaluator_normalizes_whitespace_before_comparison():
    template = PromptTemplate(
        template="Answer: {question}"
    )

    provider = create_mock_provider(
        responses=["  Paris\n"]
    )

    cases = [
        EvaluationCase(
            inputs={"question": "What is the capital of France?"},
            expected_output=" Paris ",
        ),
    ]

    results, summary = asyncio.run(
        PromptEvaluator(
            template=template,
            provider=provider,
        ).evaluate(cases)
    )

    assert results[0].actual_output == "Paris"
    assert results[0].expected_output == "Paris"
    assert results[0].passed is True
    assert summary.accuracy == 100.0


def test_prompt_evaluator_returns_zero_accuracy_for_empty_cases():
    template = PromptTemplate(
        template="Answer: {question}"
    )

    provider = create_mock_provider(
        responses=[]
    )

    results, summary = asyncio.run(
        PromptEvaluator(
            template=template,
            provider=provider,
        ).evaluate([])
    )

    assert results == []

    assert summary == EvaluationSummary(
        total_cases=0,
        passed_cases=0,
        failed_cases=0,
        accuracy=0.0,
    )

    provider.generate.assert_not_awaited()


def test_prompt_evaluator_propagates_template_validation_error():
    template = PromptTemplate(
        template="Answer: {question}"
    )

    provider = create_mock_provider(
        responses=[]
    )

    cases = [
        EvaluationCase(
            inputs={},
            expected_output="Paris",
        ),
    ]

    try:
        asyncio.run(
            PromptEvaluator(
                template=template,
                provider=provider,
            ).evaluate(cases)
        )
    except ValueError as error:
        assert "Missing template variables" in str(error)
    else:
        raise AssertionError("Expected ValueError was not raised")

    provider.generate.assert_not_awaited()


# PromptVersionComparator


def test_prompt_version_comparator_compares_prompt_versions():
    template_a = PromptTemplate(
        template="Answer the question: {question}",
        version="1.0.0",
    )

    template_b = PromptTemplate(
        template="Answer accurately: {question}",
        version="2.0.0",
    )

    provider = create_mock_provider(
        responses=[
            "Paris",   # Version A: case 1 passes
            "Berlin",  # Version A: case 2 fails
            "Paris",   # Version B: case 1 passes
            "London",  # Version B: case 2 passes
        ]
    )

    cases = [
        EvaluationCase(
            inputs={"question": "Capital of France?"},
            expected_output="Paris",
        ),
        EvaluationCase(
            inputs={"question": "Capital of England?"},
            expected_output="London",
        ),
    ]

    summary = asyncio.run(
        PromptVersionComparator(
            provider=provider,
        ).compare(
            template_a=template_a,
            template_b=template_b,
            cases=cases,
        )
    )

    assert summary.version_a == "1.0.0"
    assert summary.version_b == "2.0.0"

    assert summary.accuracy_a == 50.0
    assert summary.accuracy_b == 100.0
    assert summary.accuracy_delta == 50.0

    assert summary.improved_cases == 1
    assert summary.regressed_cases == 0
    assert summary.unchanged_cases == 1

    assert provider.generate.await_count == 4


def test_prompt_version_comparator_returns_zero_accuracy_for_empty_cases():
    template_a = PromptTemplate(
        template="Answer: {question}",
        version="1.0.0",
    )

    template_b = PromptTemplate(
        template="Answer accurately: {question}",
        version="2.0.0",
    )

    provider = create_mock_provider(
        responses=[]
    )

    summary = asyncio.run(
        PromptVersionComparator(
            provider=provider,
        ).compare(
            template_a=template_a,
            template_b=template_b,
            cases=[],
        )
    )

    assert summary.version_a == "1.0.0"
    assert summary.version_b == "2.0.0"

    assert summary.accuracy_a == 0.0
    assert summary.accuracy_b == 0.0
    assert summary.accuracy_delta == 0.0

    assert summary.improved_cases == 0
    assert summary.regressed_cases == 0
    assert summary.unchanged_cases == 0

    provider.generate.assert_not_awaited()
