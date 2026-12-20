
import pytest
from pydantic import ValidationError

from app.llm.schemas import TicketClassification
from app.llm.validation import validate_structured_output


def test_validate_structured_output_with_valid_json():
    content = """
    {
        "category": "billing",
        "priority": "high",
        "summary": "Customer was charged twice."
    }
    """

    result = validate_structured_output(
        content,
        TicketClassification,
    )

    assert isinstance(result, TicketClassification)
    assert result.category == "billing"
    assert result.priority == "high"
    assert result.summary == "Customer was charged twice."


def test_validate_structured_output_with_invalid_category():
    content = """
    {
        "category": "sales",
        "priority": "high",
        "summary": "Customer was charged twice."
    }
    """

    with pytest.raises(ValidationError):
        validate_structured_output(
            content,
            TicketClassification,
        )


def test_validate_structured_output_with_invalid_json():
    content = '{"category": "billing", "priority": "high"'

    with pytest.raises(ValidationError):
        validate_structured_output(
            content,
            TicketClassification,
        )
