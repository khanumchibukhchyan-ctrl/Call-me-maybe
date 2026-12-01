"""Tests for the incremental JSON-prefix parser."""

import pytest
from pathlib import Path

from src.constrained_decoder import JSONPrefixValidator


@pytest.mark.parametrize(
    "value",
    [
        "",
        "{",
        '{"name":',
        '{"name":"fn_add"',
        '{"name":"fn_add","parameters":{',
        '{"name":"fn_add","parameters":{"x": 1',
        '{"name":"fn_add","parameters":{"x": "hello\\"',
        '{"text":"\\u12',
        '{"name":"fn_add","parameters":{"x": true}}',
    ],
)
def test_valid_json_prefixes(value: str) -> None:
    """Valid complete or incomplete JSON prefixes are accepted."""
    assert JSONPrefixValidator(value).valid_prefix()


@pytest.mark.parametrize(
    "value",
    [
        "{invalid",
        '{"x":,}',
        '{"x": 01}',
        '{"x": "bad\\q"}',
        '{"x": 1,}',
    ],
)
def test_invalid_json_prefixes(value: str) -> None:
    """Malformed JSON prefixes are rejected."""
    assert not JSONPrefixValidator(value).valid_prefix()


def test_schema_prefix_accepts_valid_incremental_call() -> None:
    """Schema-aware prefixes accept a call that can still be completed."""
    from src.constrained_decoder import SchemaPrefixValidator
    from src.models import FunctionDefinition

    definitions = {
        "fn_add": FunctionDefinition.model_validate({
            "name": "fn_add",
            "description": "Add values.",
            "parameters": {
                "left": {"type": "number"},
                "right": {"type": "number"},
            },
        })
    }
    prefixes = [
        "{",
        '{"name":',
        "{\"name\":\"fn_",
        '{"name":"fn_add","parameters":',
        '{"name":"fn_add","parameters":{"left":',
        '{"name":"fn_add","parameters":{"left":2,',
        '{"name":"fn_add","parameters":{"left":2,"right":3}}',
    ]
    assert all(
        SchemaPrefixValidator(item, definitions).valid_prefix()
        for item in prefixes
    )


def test_schema_prefix_rejects_invalid_function_and_parameter() -> None:
    """Impossible function names, keys, and value types are masked early."""
    from src.constrained_decoder import SchemaPrefixValidator
    from src.models import FunctionDefinition

    definitions = {
        "fn_add": FunctionDefinition.model_validate({
            "name": "fn_add",
            "description": "Add values.",
            "parameters": {"value": {"type": "integer"}},
        })
    }
    invalid = [
        '{"name":"fn_bad"',
        '{"name":"fn_add","parameters":{"extra":',
        '{"name":"fn_add","parameters":{"value":"wrong"',
        '{"name":"fn_add","parameters":{}}',
        '{"name":"fn_add","parameters":{"value":1.2',
    ]
    assert all(
        not SchemaPrefixValidator(item, definitions).valid_prefix()
        for item in invalid
    )


def test_decoder_uses_schema_while_selecting_tokens(tmp_path: Path) -> None:
    """The decoder generates a compliant call with a tiny fake SDK."""
    import json

    from src.constrained_decoder import ConstrainedDecoder
    from src.models import FunctionDefinition

    expected = '{"name":"fn_echo","parameters":{"text":"hello"}}'
    vocabulary = {char: ord(char) for char in set(expected + "\x01")}
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(json.dumps(vocabulary), encoding="utf-8")

    class FakeModel:
        """Implement only the documented SDK methods used by the decoder."""

        def get_path_to_vocab_file(self) -> str:
            """Return the temporary vocabulary path."""
            return str(vocab_path)

        def encode(self, prompt: str) -> list[int]:
            """Return an empty prompt prefix for this deterministic test."""
            return []

        def decode(self, token_ids: list[int]) -> str:
            """Decode character token IDs into a string."""
            return "".join(chr(token_id) for token_id in token_ids)

        def get_logits_from_input_ids(
            self, input_ids: list[int]
        ) -> list[float]:
            """Return logits favoring the expected next character."""
            position = len(input_ids)
            target = expected[position] if position < len(expected) else "\x01"
            logits = [-100.0] * 256
            logits[ord("\x01")] = 300.0
            logits[ord(target)] = 200.0
            return logits

    definitions = {
        "fn_echo": FunctionDefinition.model_validate({
            "name": "fn_echo",
            "description": "Return text.",
            "parameters": {"text": {"type": "string"}},
        })
    }
    result = ConstrainedDecoder(FakeModel()).generate_json(
        "prompt", definitions
    )
    assert result == expected


def test_schema_prefix_enforces_enum_and_optional_parameters() -> None:
    """Enum values are constrained and optional keys may be omitted."""
    from src.constrained_decoder import SchemaPrefixValidator
    from src.models import FunctionDefinition

    definitions = {
        "fn_color": FunctionDefinition.model_validate({
            "name": "fn_color",
            "description": "Set a color.",
            "parameters": {
                "color": {"type": "string", "enum": ["red", "blue"]},
                "enabled": {"type": "boolean", "required": False},
            },
        })
    }
    valid = '{"name":"fn_color","parameters":{"color":"red"}}'
    invalid = '{"name":"fn_color","parameters":{"color":"green"'
    assert SchemaPrefixValidator(valid, definitions).valid_prefix()
    assert not SchemaPrefixValidator(invalid, definitions).valid_prefix()
