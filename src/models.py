from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


JSONType = Literal["string", "number", "integer", "boolean", "object", "array"]


class ParameterDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: JSONType
    description: str | None = None
    required: bool = True
    enum: list[Any] | None = None


class FunctionDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters: dict[str, ParameterDefinition]
    returns: dict[str, Any] = Field(default_factory=dict)

    @field_validator("parameters")
    @classmethod
    def validate_parameter_names(cls, value: dict[str, ParameterDefinition]):
        if any(not key for key in value):
            raise ValueError("Parameter names cannot be empty")
        return value


class PromptItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str

    @field_validator("prompt")
    @classmethod
    def prompt_not_empty(cls, value: str):
        if not value.strip():
            raise ValueError("Prompt cannot be empty")
        return value


class FunctionCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str
    name: str
    parameters: dict[str, Any]


class FunctionCallOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    calls: list[FunctionCall]


def validate_parameter_value(name: str, value: Any, definition: ParameterDefinition) -> Any:
    expected = definition.type
    valid = {
        "string": lambda v: isinstance(v, str),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
    }[expected]
    if not valid(value):
        raise ValueError(f"Parameter '{name}' must have type {expected}")
    if definition.enum is not None and value not in definition.enum:
        raise ValueError(f"Parameter '{name}' must be one of {definition.enum}")
    return value


def validate_call(call: dict[str, Any], definitions: dict[str, FunctionDefinition]) -> FunctionCall:
    parsed = FunctionCall.model_validate(call)
    if parsed.name not in definitions:
        raise ValueError(f"Unknown function: {parsed.name}")
    definition = definitions[parsed.name]
    expected = {k for k, v in definition.parameters.items() if v.required}
    supplied = set(parsed.parameters)
    if expected != supplied and not expected.issubset(supplied):
        missing = sorted(expected - supplied)
        raise ValueError(f"Missing required parameters: {missing}")
    extra = supplied - set(definition.parameters)
    if extra:
        raise ValueError(f"Unexpected parameters: {sorted(extra)}")
    for key, value in parsed.parameters.items():
        validate_parameter_value(key, value, definition.parameters[key])
    return parsed
