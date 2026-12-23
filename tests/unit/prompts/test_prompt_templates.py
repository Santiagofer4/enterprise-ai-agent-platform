
import pytest

from app.prompts.templates import (
    FewShotPromptTemplate,
    PromptTemplate,
    wrap_untrusted_data,
)


# PromptTemplate


def test_prompt_template_builds_prompt_with_variables():
    template = PromptTemplate(
        template="Hello {name}, welcome to {platform}."
    )

    result = template.build_prompt(
        name="Alice",
        platform="AI Platform",
    )

    assert result == "Hello Alice, welcome to AI Platform."


def test_prompt_template_extracts_required_variables():
    template = PromptTemplate(
        template="Hello {name}, your task is {task}."
    )

    assert template.required_variables == {"name", "task"}


def test_prompt_template_supports_template_metadata():
    template = PromptTemplate(
        template="Hello {name}",
        name="greeting",
        version="2.0.0",
        description="A greeting prompt.",
    )

    assert template.name == "greeting"
    assert template.version == "2.0.0"
    assert template.description == "A greeting prompt."


def test_prompt_template_raises_error_when_variable_is_missing():
    template = PromptTemplate(
        template="Hello {name}, welcome to {platform}."
    )

    with pytest.raises(ValueError, match="Missing template variables"):
        template.build_prompt(name="Alice")


def test_prompt_template_raises_error_when_extra_variable_is_provided():
    template = PromptTemplate(
        template="Hello {name}."
    )

    with pytest.raises(ValueError, match="Unexpected template variables"):
        template.build_prompt(name="Alice", age="30")


def test_prompt_template_builds_prompt_without_variables():
    template = PromptTemplate(
        template="You are a helpful assistant."
    )

    result = template.build_prompt()

    assert result == "You are a helpful assistant."


# FewShotPromptTemplate


def test_few_shot_prompt_template_builds_prompt():
    template = FewShotPromptTemplate(
        template=(
            "Classify the following text.\n\n"
            "Examples:\n{examples}\n\n"
            "Text: {text}"
        ),
        example_template="Text: {text}\nLabel: {label}",
        examples=[
            {"text": "I love this", "label": "positive"},
            {"text": "I hate this", "label": "negative"},
        ],
    )

    result = template.build_prompt(
        text="This is great"
    )

    assert "Text: I love this\nLabel: positive" in result
    assert "Text: I hate this\nLabel: negative" in result
    assert "Text: This is great" in result


def test_few_shot_prompt_template_raises_error_without_examples_variable():
    with pytest.raises(
        ValueError,
        match="The main template must contain the \\{examples\\} variable",
    ):
        FewShotPromptTemplate(
            template="Classify the text: {text}",
            example_template="Text: {text}\nLabel: {label}",
            examples=[
                {"text": "Hello", "label": "greeting"},
            ],
        )


def test_few_shot_prompt_template_raises_error_with_empty_examples():
    with pytest.raises(
        ValueError,
        match="At least one example must be provided",
    ):
        FewShotPromptTemplate(
            template="Examples:\n{examples}\nText: {text}",
            example_template="Text: {text}\nLabel: {label}",
            examples=[],
        )


def test_few_shot_prompt_template_raises_error_when_example_variable_is_missing():
    with pytest.raises(ValueError, match="Invalid example at index 0"):
        FewShotPromptTemplate(
            template="Examples:\n{examples}\nText: {text}",
            example_template="Text: {text}\nLabel: {label}",
            examples=[
                {"text": "Hello"},
            ],
        )


def test_few_shot_prompt_template_raises_error_when_example_has_extra_variable():
    with pytest.raises(ValueError, match="Invalid example at index 0"):
        FewShotPromptTemplate(
            template="Examples:\n{examples}\nText: {text}",
            example_template="Text: {text}\nLabel: {label}",
            examples=[
                {
                    "text": "Hello",
                    "label": "greeting",
                    "extra": "unexpected",
                },
            ],
        )


# wrap_untrusted_data


def test_wrap_untrusted_data_wraps_value_with_tag():
    result = wrap_untrusted_data(
        value="User input",
        tag="user_input",
    )

    assert result == (
        "<user_input>\n"
        "User input\n"
        "</user_input>"
    )


def test_wrap_untrusted_data_escapes_html_characters():
    result = wrap_untrusted_data(
        value='<script>alert("xss")</script>',
    )

    assert result == (
        "<user_input>\n"
        "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;\n"
        "</user_input>"
    )


@pytest.mark.parametrize(
    "tag",
    [
        "invalid tag",
        "123tag",
        "tag-name",
        "tag.name",
        "",
    ],
)
def test_wrap_untrusted_data_raises_error_for_invalid_tag(tag):
    with pytest.raises(ValueError, match="Invalid tag name"):
        wrap_untrusted_data(
            value="User input",
            tag=tag,
        )


def test_wrap_untrusted_data_accepts_tag_with_underscore_and_numbers():
    result = wrap_untrusted_data(
        value="User input",
        tag="user_input_123",
    )

    assert result.startswith("<user_input_123>\n")
    assert result.endswith("\n</user_input_123>")
