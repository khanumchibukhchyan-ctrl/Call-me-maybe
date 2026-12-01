"""Select a function and extract its arguments with the language model."""

from __future__ import annotations

import json
from typing import Any

from src.constrained_decoder import ConstrainedDecoder
from src.models import FunctionDefinition, validate_call


class FunctionSelector:
    """Build prompts and validate model-selected function calls."""

    def __init__(
        self,
        model: Any,
        definitions: dict[str, FunctionDefinition],
    ) -> None:
        """Initialize the selector with the SDK model and function schemas."""
        self.model = model
        self.definitions = definitions
        self.decoder = ConstrainedDecoder(model)

    def _build_prompt(self, user_prompt: str) -> str:
        """Build a prompt containing the available function schemas."""
        available: list[dict[str, Any]] = []
        for definition in self.definitions.values():
            parameters = {
                key: {
                    "type": value.type,
                    "description": value.description,
                    "required": value.required,
                    "enum": value.enum,
                }
                for key, value in definition.parameters.items()
            }
            available.append({
                "name": definition.name,
                "description": definition.description,
                "parameters": parameters,
            })

        return (
            "You are a function-calling engine. Select exactly one function "
            "from the definitions and extract its arguments. Do not execute "
            "the function or answer the user. Use only information explicitly "
            "present or safely implied by the request. Return one JSON object "
            "with keys name and parameters. The name must exactly match "
            "one available function. Include every required parameter and no "
            "unknown parameters. Match parameter JSON types. The output key "
            "order must be name, then parameters. Inside parameters, use the "
            "same key order as the corresponding definition. Do not add "
            "markdown or explanation.\n"
            f"FUNCTIONS:\n{json.dumps(available, ensure_ascii=False)}\n"
            f"USER REQUEST:\n{user_prompt}\nJSON:"
        )

    def select(self, user_prompt: str) -> dict[str, Any]:
        """Generate and validate one model-selected function call."""
        raw = self.decoder.generate_json(
            self._build_prompt(user_prompt),
            self.definitions,
        )
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Model returned invalid JSON: {exc}") from exc
        if not isinstance(data, dict) or set(data) != {"name", "parameters"}:
            raise ValueError(
                "Model output must contain exactly name and parameters"
            )
        call = {
            "prompt": user_prompt,
            "name": data["name"],
            "parameters": data["parameters"],
        }
        validated = validate_call(call, self.definitions)
        return validated.model_dump()
