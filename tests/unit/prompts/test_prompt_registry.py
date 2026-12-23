
import pytest

from app.prompts.prompt_registry import (
    PROMPT_REGISTRY,
    build_prompts,
)


def test_prompt_registry_contains_general_assistant():
    assert "general_assistant" in PROMPT_REGISTRY

    templates = PROMPT_REGISTRY["general_assistant"]

    assert "system" in templates
    assert "user" in templates


def test_build_prompts_returns_system_and_user_prompts():
    system_prompt, user_prompt = build_prompts(
        template_name="general_assistant",
        system_variables={"style": "professional"},
        user_variables={"task": "Explain AI agents"},
    )

    assert system_prompt == (
        "You are a helpful assistant. "
        "Respond in a professional manner."
    )

    assert user_prompt == "Explain AI agents"


def test_build_prompts_raises_error_for_unknown_template():
    with pytest.raises(
        ValueError,
        match="Unknown prompt template: unknown_template",
    ):
        build_prompts(
            template_name="unknown_template",
            system_variables={},
            user_variables={},
        )


def test_build_prompts_raises_error_when_system_variable_is_missing():
    with pytest.raises(ValueError, match="Missing template variables"):
        build_prompts(
            template_name="general_assistant",
            system_variables={},
            user_variables={"task": "Explain AI agents"},
        )


def test_build_prompts_raises_error_when_user_variable_is_missing():
    with pytest.raises(ValueError, match="Missing template variables"):
        build_prompts(
            template_name="general_assistant",
            system_variables={"style": "professional"},
            user_variables={},
        )


def test_build_prompts_raises_error_when_system_variable_is_extra():
    with pytest.raises(ValueError, match="Unexpected template variables"):
        build_prompts(
            template_name="general_assistant",
            system_variables={
                "style": "professional",
                "language": "English",
            },
            user_variables={"task": "Explain AI agents"},
        )


def test_build_prompts_raises_error_when_user_variable_is_extra():
    with pytest.raises(ValueError, match="Unexpected template variables"):
        build_prompts(
            template_name="general_assistant",
            system_variables={"style": "professional"},
            user_variables={
                "task": "Explain AI agents",
                "context": "Additional context",
            },
        )
