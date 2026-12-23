
from dataclasses import dataclass

from app.llm.providers.base import LLMProvider
from app.llm.schemas import LLMRequest
from app.prompts.templates import PromptTemplate


@dataclass
class EvaluationCase:
    inputs: dict[str, str]
    expected_output: str


@dataclass
class EvaluationResult:
    expected_output: str
    actual_output: str
    passed: bool


@dataclass
class EvaluationSummary:
    total_cases: int
    passed_cases: int
    failed_cases: int
    accuracy: float


class PromptEvaluator:

    def __init__(
        self,
        template: PromptTemplate,
        provider: LLMProvider,
    ):
        self.template = template
        self.provider = provider

    async def evaluate(
        self,
        cases: list[EvaluationCase],
    ) -> tuple[list[EvaluationResult], EvaluationSummary]:

        results = []

        # Evaluates each case using the configured prompt template.
        for case in cases:
            prompt = self.template.build_prompt(**case.inputs)

            # Sends the generated prompt to the LLM provider.
            response = await self.provider.generate(
                LLMRequest(prompt=prompt)
            )

            # Normalizes whitespace before comparing outputs.
            actual_output = response.content.strip()
            expected_output = case.expected_output.strip()

            # Uses exact match to determine whether the case passed.
            passed = actual_output == expected_output

            results.append(
                EvaluationResult(
                    expected_output=expected_output,
                    actual_output=actual_output,
                    passed=passed,
                )
            )

        # Calculates the total number of evaluated cases.
        total_cases = len(results)

        # Counts the cases that produced the expected output.
        passed_cases = sum(
            1 for result in results if result.passed
        )

        # Calculates the number of failed cases.
        failed_cases = total_cases - passed_cases

        # Calculates accuracy as the percentage of passed cases.
        accuracy = (
            passed_cases / total_cases * 100
            if total_cases > 0
            else 0.0
        )

        # Builds the aggregated evaluation summary.
        summary = EvaluationSummary(
            total_cases=total_cases,
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            accuracy=accuracy,
        )

        # Returns individual results and aggregated metrics.
        return results, summary



@dataclass
class PromptComparisonSummary:
    # Stores metrics comparing two prompt versions.
    version_a: str
    version_b: str
    accuracy_a: float
    accuracy_b: float
    accuracy_delta: float
    improved_cases: int
    regressed_cases: int
    unchanged_cases: int


class PromptVersionComparator:

    def __init__(self, provider: LLMProvider):
        # Reuses the same provider to evaluate both prompt versions.
        self.provider = provider

    async def compare(
        self,
        template_a: PromptTemplate,
        template_b: PromptTemplate,
        cases: list[EvaluationCase],
    ) -> PromptComparisonSummary:

        evaluator_a = PromptEvaluator(
            template=template_a,
            provider=self.provider,
        )

        evaluator_b = PromptEvaluator(
            template=template_b,
            provider=self.provider,
        )

        # Evaluates both prompt versions against the same dataset.
        results_a, summary_a = await evaluator_a.evaluate(cases)
        results_b, summary_b = await evaluator_b.evaluate(cases)

        improved_cases = sum(
            1
            for result_a, result_b in zip(results_a, results_b)
            if not result_a.passed and result_b.passed
        )

        regressed_cases = sum(
            1
            for result_a, result_b in zip(results_a, results_b)
            if result_a.passed and not result_b.passed
        )

        unchanged_cases = sum(
            1
            for result_a, result_b in zip(results_a, results_b)
            if result_a.passed == result_b.passed
        )

        # Calculates the accuracy difference in percentage points.
        accuracy_delta = summary_b.accuracy - summary_a.accuracy

        return PromptComparisonSummary(
            version_a=template_a.version,
            version_b=template_b.version,
            accuracy_a=summary_a.accuracy,
            accuracy_b=summary_b.accuracy,
            accuracy_delta=accuracy_delta,
            improved_cases=improved_cases,
            regressed_cases=regressed_cases,
            unchanged_cases=unchanged_cases,
        )
