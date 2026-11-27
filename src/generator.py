from __future__ import annotations

from typing import Any

from src.function_selector import FunctionSelector
from src.models import FunctionDefinition


class FunctionCallGenerator:
    def __init__(
        self,
        model: Any,
        definitions: dict[str, FunctionDefinition],
    ):
        self.selector = FunctionSelector(model, definitions)

    def generate(self, prompt: str) -> dict[str, Any]:
        return self.selector.select(prompt)

    def generate_many(self, prompts: list[str]) -> list[dict[str, Any]]:
        results = []
        for prompt in prompts:
            results.append(self.generate(prompt))
        return results
