"""Read and write the JSON files used by the application."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.models import FunctionDefinition, PromptItem


class InputFileError(Exception):
    """Raise when an input or output file cannot be processed."""


def read_json(path: str | Path) -> Any:
    """Read a JSON file and report file or syntax errors clearly."""
    file_path = Path(path)
    try:
        with file_path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError as exc:
        raise InputFileError(f"File not found: {file_path}") from exc
    except json.JSONDecodeError as exc:
        message = (
            f"Invalid JSON in {file_path}, line {exc.lineno}, "
            f"column {exc.colno}: {exc.msg}"
        )
        raise InputFileError(message) from exc
    except OSError as exc:
        raise InputFileError(f"Cannot read {file_path}: {exc}") from exc


def load_definitions(path: str | Path) -> dict[str, FunctionDefinition]:
    """Load, validate, and index the available function definitions."""
    raw = read_json(path)
    if not isinstance(raw, list):
        raise InputFileError("Function definitions must be a JSON array")

    definitions: dict[str, FunctionDefinition] = {}
    try:
        for item in raw:
            definition = FunctionDefinition.model_validate(item)
            if definition.name in definitions:
                raise InputFileError(
                    f"Duplicate function name: {definition.name}"
                )
            definitions[definition.name] = definition
    except ValidationError as exc:
        raise InputFileError(f"Invalid function definition: {exc}") from exc

    if not definitions:
        raise InputFileError("No function definitions were provided")
    return definitions


def load_prompts(path: str | Path) -> list[PromptItem]:
    """Load and validate the prompt array."""
    raw = read_json(path)
    if not isinstance(raw, list):
        raise InputFileError("Input prompts must be a JSON array")
    try:
        return [PromptItem.model_validate(item) for item in raw]
    except ValidationError as exc:
        raise InputFileError(f"Invalid prompt input: {exc}") from exc


def write_calls(path: str | Path, calls: list[dict[str, Any]]) -> None:
    """Write function calls as strict, UTF-8 JSON."""
    file_path = Path(path)
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open("w", encoding="utf-8") as file:
            json.dump(
                calls,
                file,
                ensure_ascii=False,
                indent=4,
                allow_nan=False,
            )
            file.write("\n")
    except (OSError, TypeError, ValueError) as exc:
        raise InputFileError(
            f"Cannot write output file {file_path}: {exc}"
        ) from exc
