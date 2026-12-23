
from app.prompts.templates import PromptBuilder, PromptTemplate


PROMPT_REGISTRY: dict[str, dict[str, PromptBuilder]] = {
    "general_assistant": {
        "system": PromptTemplate(
            template=(
                "You are a helpful assistant. "
                "Respond in a {style} manner."
            ),
            name="general_assistant_system",
            version="1.0.0",
            description="Defines the assistant's behavior and response style.",
        ),
        "user": PromptTemplate(
            template="{task}",
            name="general_assistant_user",
            version="1.0.0",
            description="Contains the user's task.",
        ),
    },
}


def build_prompts(
    template_name: str,
    system_variables: dict[str, str],
    user_variables: dict[str, str],
) -> tuple[str, str]:
    if template_name not in PROMPT_REGISTRY:
        raise ValueError(
            f"Unknown prompt template: {template_name}"
        )

    templates = PROMPT_REGISTRY[template_name]

    system_prompt = templates["system"].build_prompt(
        **system_variables
    )

    user_prompt = templates["user"].build_prompt(
        **user_variables
    )

    return system_prompt, user_prompt
