"""Tests for function-definition and call validation."""

import pytest
from typing import Any
from pydantic import ValidationError

from src.models import (
    FunctionDefinition,
    ParameterDefinition,
    PromptItem,
    validate_call,
)


def sample_definition() -> dict[str, Any]:
    """Return a small function definition for validation tests."""
    return {
        "name": "fn_add",
        "description": "Add two values.",
        "parameters": {
            "left": {"type": "number"},
            "right": {"type": "number"},
        },
        "returns": {"type": "number"},
    }


def test_prompt_rejects_whitespace() -> None:
    """A prompt must contain non-whitespace text."""
    with pytest.raises(ValidationError):
        PromptItem(prompt="   ")


def test_definition_is_parsed() -> None:
    """Valid function definitions are represented by Pydantic models."""
    definition = FunctionDefinition.model_validate(sample_definition())
    assert definition.name == "fn_add"
    assert definition.parameters["left"].type == "number"


def test_parameter_rejects_boolean_as_number() -> None:
    """Python booleans must not be accepted as JSON numbers."""
    definition = ParameterDefinition(type="number")
    with pytest.raises(ValueError):
        from src.models import validate_parameter_value
        validate_parameter_value("value", True, definition)


def test_call_accepts_correct_arguments() -> None:
    """A call with all required, correctly typed arguments is accepted."""
    definitions = {
        "fn_add": FunctionDefinition.model_validate(sample_definition())
    }
    call = validate_call(
        {
            "prompt": "Add 1 and 2",
            "name": "fn_add",
            "parameters": {"left": 1.0, "right": 2.0},
        },
        definitions,
    )
    assert call.name == "fn_add"


def test_call_rejects_missing_argument() -> None:
    """A call missing a required parameter is rejected."""
    definitions = {
        "fn_add": FunctionDefinition.model_validate(sample_definition())
    }
    with pytest.raises(ValueError, match="Missing required"):
        validate_call(
            {
                "prompt": "Add 1 and 2",
                "name": "fn_add",
                "parameters": {"left": 1.0},
            },
            definitions,
        )


def test_call_rejects_extra_argument() -> None:
    """A call cannot include parameters absent from the definition."""
    definitions = {
        "fn_add": FunctionDefinition.model_validate(sample_definition())
    }
    with pytest.raises(ValueError, match="Unexpected parameters"):
        validate_call(
            {
                "prompt": "Add 1 and 2",
                "name": "fn_add",
                "parameters": {
                    "left": 1.0,
                    "right": 2.0,
                    "extra": 3.0,
                },
            },
            definitions,
        )


def test_definition_rejects_enum_values_with_wrong_type() -> None:
    """Parameter enums must use the parameter's declared JSON type."""
    with pytest.raises(ValidationError):
        ParameterDefinition(type="integer", enum=["one"])


def test_parameter_rejects_non_finite_number() -> None:
    """JSON number validation rejects infinity and NaN values."""
    from src.models import validate_parameter_value

    with pytest.raises(ValueError):
        validate_parameter_value(
            "value", float("inf"), ParameterDefinition(type="number")
        )


def test_prompt_rejects_non_string_input() -> None:
    """Strict Pydantic models do not coerce numbers into prompt strings."""
    with pytest.raises(ValidationError):
        PromptItem(prompt=123)  # type: ignore[arg-type]
