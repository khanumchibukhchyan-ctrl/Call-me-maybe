from typing import Any, Dict, List, Union
from pydantic import BaseModel, Field


class ParameterSpec(BaseModel):
    type: str
    description: str | None = None


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: Dict[str, ParameterSpec] = Field(default_factory=dict)
    returns: Dict[str, Any] = Field(default_factory=dict)


class TestCase(BaseModel):
    prompt: str


PrimitiveValue = Union[str, int, float, bool]


class FunctionCallResult(BaseModel):
    prompt: str
    name: str
    parameters: Dict[str, PrimitiveValue]