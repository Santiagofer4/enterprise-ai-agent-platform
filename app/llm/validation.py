
import json

from jsonschema import Draft202012Validator


def validate_json_schema(schema: dict) -> None:
    """
    Validates that a JSON Schema is correctly defined.
    """
    Draft202012Validator.check_schema(schema)


def validate_structured_output(
    content: str,
    schema: dict,
) -> dict:
    """
    Parses a JSON string and validates it against a JSON Schema.
    """
    parsed_content = json.loads(content)

    validator = Draft202012Validator(schema)
    validator.validate(parsed_content)

    return parsed_content
