from __future__ import annotations

import json
from typing import Any

from src.constrained_decoder import ConstrainedDecoder
from src.models import FunctionDefinition, validate_call


class FunctionSelector:
    def __init__(self, model: Any, definitions: dict[str, FunctionDefinition]):
        self.model = model
        self.definitions = definitions
        self.decoder = ConstrainedDecoder(model)

    def _build_prompt(self, user_prompt: str) -> str:
        available = [
            {
                "name": definition.name,
                "description": definition.description,
                "parameters": {
                    key: {
                        "type": value.type,
                        "description": value.description,
                        "required": value.required,
                        "enum": value.enum,
                    }
                    for key, value in definition.parameters.items()
                },
            }
            for definition in self.definitions.values()
        ]
        return (
            "You are a function-calling engine. Select exactly one function from "
            "the available definitions and extract its arguments from the request. "
            "Do not execute the function. Do not answer the user. Use only information "
            "explicitly present or safely implied by the request. Return one JSON object "
            'with exactly this structure: {"name":"function_name","parameters":{}}. '
            "Use JSON numbers for number/integer, JSON strings for string, and JSON "
            "booleans for boolean. Do not add markdown or explanation.\n"
            f"FUNCTIONS:\n{json.dumps(available, ensure_ascii=False)}\n"
            f"USER REQUEST:\n{user_prompt}\n"
            "JSON:"
        )

    def select(self, user_prompt: str) -> dict[str, Any]:
        raw = self.decoder.generate_json(self._build_prompt(user_prompt))
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Model returned invalid JSON: {exc}") from exc
        call = {
            "prompt": user_prompt,
            "name": data.get("name"),
            "parameters": data.get("parameters"),
        }
        validated = validate_call(call, self.definitions)
        return validated.model_dump()
