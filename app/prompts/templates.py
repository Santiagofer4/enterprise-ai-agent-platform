
from string import Formatter
import html
import re
from typing import Protocol


class PromptBuilder(Protocol):
    """Defines the contract for objects that build prompts."""

    def build_prompt(self, **kwargs: str) -> str:
        ...


def wrap_untrusted_data(
    value: str,
    tag: str = "user_input",
) -> str:
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", tag):
        raise ValueError("Invalid tag name")

    escaped_value = html.escape(value, quote=True)

    return (
        f"<{tag}>\n"
        f"{escaped_value}\n"
        f"</{tag}>"
    )


class PromptTemplate:

    def __init__(
        self,
        template: str,
        name: str = "unnamed",
        version: str = "1.0.0",
        description: str = "",
    ):
        self.template = template
        self.name = name
        self.version = version
        self.description = description

        self.required_variables = self._extract_variables()

    def _extract_variables(self) -> set[str]:
        variables = {
            field_name
            for _, field_name, _, _ in Formatter().parse(self.template)
            if field_name is not None
        }

        return variables

    def build_prompt(self, **kwargs: str) -> str:
        missing_variables = self.required_variables - kwargs.keys()
        extra_variables = kwargs.keys() - self.required_variables

        if missing_variables:
            raise ValueError(
                f"Missing template variables: {missing_variables}"
            )

        if extra_variables:
            raise ValueError(
                f"Unexpected template variables: {extra_variables}"
            )

        return self.template.format(**kwargs)


class FewShotPromptTemplate:

    def __init__(
        self,
        template: str,
        example_template: str,
        examples: list[dict[str, str]],
    ):
        self.prompt_template = PromptTemplate(template)
        self.example_template = PromptTemplate(example_template)
        self.examples = examples

        self._validate_template()
        self._validate_examples()

    def _validate_template(self) -> None:
        if "examples" not in self.prompt_template.required_variables:
            raise ValueError(
                "The main template must contain the {examples} variable"
            )

    def _validate_examples(self) -> None:
        if not self.examples:
            raise ValueError(
                "At least one example must be provided"
            )

        required_variables = self.example_template.required_variables

        for index, example in enumerate(self.examples):
            missing_variables = required_variables - example.keys()
            extra_variables = example.keys() - required_variables

            if missing_variables or extra_variables:
                raise ValueError(
                    f"Invalid example at index {index}. "
                    f"Missing variables: {missing_variables}. "
                    f"Unexpected variables: {extra_variables}."
                )

    def build_prompt(self, **kwargs: str) -> str:
        formatted_examples = [
            self.example_template.build_prompt(**example)
            for example in self.examples
        ]

        examples_text = "\n\n".join(formatted_examples)

        return self.prompt_template.build_prompt(
            examples=examples_text,
            **kwargs,
        )
