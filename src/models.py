"""Pydantic models and validation helpers for function-calling data."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


JSONType = Literal["string", "number", "integer", "boolean", "object", "array"]


class ParameterDefinition(BaseModel):
    """Describe one function parameter and its JSON value constraints."""

    model_config = ConfigDict(extra="forbid", strict=True)

    type: JSONType
    description: str | None = None
    required: bool = True
    enum: list[Any] | None = None

    @field_validator("enum")
    @classmethod
    def validate_enum_types(
        cls, values: list[Any] | None, info: Any
    ) -> list[Any] | None:
        """Ensure enum values have the parameter's declared JSON type."""
        if values is None:
            return None
        expected = info.data.get("type")
        if expected is None:
            return values
        for value in values:
            valid = {
                "string": isinstance(value, str),
                "number": (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and (not isinstance(value, float) or math.isfinite(value))
                ),
                "integer": (
                    isinstance(value, int) and not isinstance(value, bool)
                ),
                "boolean": isinstance(value, bool),
                "object": isinstance(value, dict),
                "array": isinstance(value, list),
            }[expected]
            if not valid:
                raise ValueError(f"Enum values must have type {expected}")
        return values


class FunctionDefinition(BaseModel):
    """Describe a callable function and its parameter schema."""

    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters: dict[str, ParameterDefinition]
    returns: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name", "description")
    @classmethod
    def non_blank_text(cls, value: str) -> str:
        """Reject names and descriptions containing only whitespace."""
        if not value.strip():
            raise ValueError("Function name and description cannot be blank")
        return value

    @field_validator("parameters")
    @classmethod
    def validate_parameter_names(
        cls, value: dict[str, ParameterDefinition]
    ) -> dict[str, ParameterDefinition]:
        """Reject empty parameter names."""
        if any(not name.strip() for name in value):
            raise ValueError("Parameter names cannot be empty")
        return value


class PromptItem(BaseModel):
    """Represent one natural-language prompt from the input file."""

    model_config = ConfigDict(extra="forbid", strict=True)

    prompt: str = Field(min_length=1)

    @field_validator("prompt")
    @classmethod
    def prompt_not_empty(cls, value: str) -> str:
        """Reject prompts containing only whitespace."""
        if not value.strip():
            raise ValueError("Prompt cannot be empty")
        return value


class FunctionCall(BaseModel):
    """Represent the exact output object required by the subject."""

    model_config = ConfigDict(extra="forbid", strict=True)

    prompt: str
    name: str
    parameters: dict[str, Any]


def validate_parameter_value(
    name: str,
    value: Any,
    definition: ParameterDefinition,
) -> Any:
    """Validate a decoded value against one parameter definition."""
    expected = definition.type
    validators = {
        "string": lambda item: isinstance(item, str),
        "number": lambda item: (
            isinstance(item, (int, float))
            and not isinstance(item, bool)
            and (not isinstance(item, float) or math.isfinite(item))
        ),
        "integer": lambda item: (
            isinstance(item, int) and not isinstance(item, bool)
        ),
        "boolean": lambda item: isinstance(item, bool),
        "object": lambda item: isinstance(item, dict),
        "array": lambda item: isinstance(item, list),
    }
    if not validators[expected](value):
        raise ValueError(f"Parameter '{name}' must have type {expected}")
    if definition.enum is not None and value not in definition.enum:
        raise ValueError(
            f"Parameter '{name}' must be one of {definition.enum}"
        )
    return value


def validate_call(
    call: dict[str, Any],
    definitions: dict[str, FunctionDefinition],
) -> FunctionCall:
    """Validate selection, required keys, and parameter value types."""
    parsed = FunctionCall.model_validate(call)
    if parsed.name not in definitions:
        raise ValueError(f"Unknown function: {parsed.name}")

    definition = definitions[parsed.name]
    required = {
        key for key, parameter in definition.parameters.items()
        if parameter.required
    }
    supplied = set(parsed.parameters)
    missing = required - supplied
    extra = supplied - set(definition.parameters)
    if missing:
        raise ValueError(f"Missing required parameters: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unexpected parameters: {sorted(extra)}")

    for key, value in parsed.parameters.items():
        validate_parameter_value(key, value, definition.parameters[key])
    return parsed
