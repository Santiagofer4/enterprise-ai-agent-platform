
import json

import pytest
from jsonschema import SchemaError, ValidationError

from app.llm.validation import (
    validate_json_schema,
    validate_structured_output,
)


TICKET_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {
            "type": "string",
            "enum": ["technical_issue", "billing", "account", "other"],
        },
        "priority": {
            "type": "string",
            "enum": ["low", "medium", "high"],
        },
        "summary": {
            "type": "string",
        },
    },
    "required": ["category", "priority", "summary"],
}


def test_validate_json_schema_with_valid_schema():
    validate_json_schema(TICKET_SCHEMA)


def test_validate_json_schema_with_invalid_schema():
    schema = {
        "type": "invalid_type",
    }

    with pytest.raises(SchemaError):
        validate_json_schema(schema)


def test_validate_structured_output_with_valid_json():
    content = """
    {
        "category": "billing",
        "priority": "high",
        "summary": "Customer was charged twice."
    }
    """

    result = validate_structured_output(content, TICKET_SCHEMA)

    assert isinstance(result, dict)
    assert result["category"] == "billing"
    assert result["priority"] == "high"
    assert result["summary"] == "Customer was charged twice."


def test_validate_structured_output_with_invalid_category():
    content = """
    {
        "category": "sales",
        "priority": "high",
        "summary": "Customer was charged twice."
    }
    """

    with pytest.raises(ValidationError):
        validate_structured_output(content, TICKET_SCHEMA)


def test_validate_structured_output_with_invalid_json():
    content = '{"category": "billing", "priority": "high"'

    with pytest.raises(json.JSONDecodeError):
        validate_structured_output(content, TICKET_SCHEMA)
