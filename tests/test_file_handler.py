"""Tests for JSON file loading and writing."""

import json
from pathlib import Path

import pytest

from src.file_handler import (
    InputFileError,
    load_prompts,
    read_json,
    write_calls,
)


def test_read_json_missing_file(tmp_path: Path) -> None:
    """Missing files produce a clear application error."""
    with pytest.raises(InputFileError, match="File not found"):
        read_json(tmp_path / "missing.json")


def test_load_prompts(tmp_path: Path) -> None:
    """Prompt arrays are loaded and validated."""
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps([{"prompt": "hello"}]), encoding="utf-8")
    prompts = load_prompts(path)
    assert prompts[0].prompt == "hello"


def test_write_calls_creates_parent_directory(tmp_path: Path) -> None:
    """Output writing creates missing parent directories."""
    path = tmp_path / "nested" / "calls.json"
    call = {
        "prompt": "hi",
        "name": "fn_greet",
        "parameters": {"name": "Ada"},
    }
    write_calls(str(path), [call])
    output = json.loads(path.read_text(encoding="utf-8"))
    assert output[0]["name"] == "fn_greet"
