
from app.prompts.templates import (
    FewShotPromptTemplate,
    PromptBuilder,
    PromptTemplate,
)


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
    "sentiment_classifier": {
        "system": PromptTemplate(
            template=(
                "You are a sentiment classifier. "
                "{instruction}"
            ),
            name="sentiment_classifier_system",
            version="1.0.0",
            description="Defines the sentiment classification behavior.",
        ),
        "user": FewShotPromptTemplate(
            template=(
                "Classify the sentiment of the following text "
                "using one of these labels: positive, negative, neutral.\n\n"
                "Examples:\n"
                "{examples}\n\n"
                "Text: {text}\n"
                "Sentiment:"
            ),
            example_template=(
                "Text: {text}\n"
                "Sentiment: {sentiment}"
            ),
            examples=[
                {
                    "text": "I absolutely love this product.",
                    "sentiment": "positive",
                },
                {
                    "text": "This was a terrible experience.",
                    "sentiment": "negative",
                },
                {
                    "text": "The product arrived yesterday.",
                    "sentiment": "neutral",
                },
            ],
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
