
from pydantic import BaseModel


def validate_structured_output(
    content: str,
    schema: type[BaseModel],
) -> BaseModel:
    """
    Parses a JSON string and validates it against a Pydantic model.
    """
    return schema.model_validate_json(content)
