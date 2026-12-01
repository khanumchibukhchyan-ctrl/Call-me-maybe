"""Generate one or more structured function calls."""

from __future__ import annotations

from typing import Any

from src.function_selector import FunctionSelector
from src.models import FunctionDefinition


class FunctionCallGenerator:
    """Coordinate model-based function selection for prompt batches."""

    def __init__(
        self,
        model: Any,
        definitions: dict[str, FunctionDefinition],
    ) -> None:
        """Create a generator from a model and validated function schemas."""
        self.selector = FunctionSelector(model, definitions)

    def generate(self, prompt: str) -> dict[str, Any]:
        """Generate one validated function call."""
        return self.selector.select(prompt)

    def generate_many(self, prompts: list[str]) -> list[dict[str, Any]]:
        """Generate calls for prompts in their original order."""
        return [self.generate(prompt) for prompt in prompts]
