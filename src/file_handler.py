import json
from pathlib import Path
from typing import Any, List
from pydantic import ValidationError

from src.models import FunctionCallResult, FunctionDefinition, TestCase


class FileHandlerError(Exception):
    """Raised when input/output files are missing, unreadable, or invalid."""


def load_json_array(file_path: Path) -> List[Any]:
    """Load and parse a JSON array from disk."""
    if not file_path.exists() or not file_path.is_file():
        raise FileHandlerError(f"File not found: {file_path}")
    try:
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise FileHandlerError(f"Failed to read JSON from {file_path}: {exc}") from exc

    if not isinstance(data, list):
        raise FileHandlerError(f"Expected a JSON array in {file_path}")
    return data


def load_function_definitions(file_path: Path) -> List[FunctionDefinition]:
    """Load and validate function definitions."""
    raw_items = load_json_array(file_path)
    try:
        return [FunctionDefinition.model_validate(item) for item in raw_items]
    except ValidationError as exc:
        raise FileHandlerError(f"Invalid function definition schema in {file_path}: {exc}") from exc


def load_test_cases(file_path: Path) -> List[TestCase]:
    """Load and validate test prompts."""
    raw_items = load_json_array(file_path)
    try:
        return [TestCase.model_validate(item) for item in raw_items]
    except ValidationError as exc:
        raise FileHandlerError(f"Invalid test case schema in {file_path}: {exc}") from exc


def write_results(file_path: Path, results: List[FunctionCallResult]) -> None:
    """Write validated function call results to JSON."""
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [item.model_dump() for item in results]
        with file_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    except OSError as exc:
        raise FileHandlerError(f"Failed to write output file {file_path}: {exc}") from exc