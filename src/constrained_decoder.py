"""Schema-aware constrained decoding for JSON function calls."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np

from src.models import FunctionDefinition


_NUMBER_RE = re.compile(
    r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
)
_INTEGER_RE = re.compile(r"-?(?:0|[1-9][0-9]*)")


class JSONPrefixValidator:
    """Check whether text is a complete JSON value or a valid JSON prefix."""

    def __init__(self, text: str) -> None:
        """Create a prefix parser for text."""
        self.text = text
        self.pos = 0

    def _ws(self) -> None:
        """Skip JSON whitespace."""
        while self.pos < len(self.text) and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def _string(self) -> bool:
        """Consume a JSON string, including an incomplete final string."""
        if self.pos >= len(self.text) or self.text[self.pos] != '"':
            return False
        self.pos += 1
        while self.pos < len(self.text):
            char = self.text[self.pos]
            self.pos += 1
            if char == '"':
                return True
            if ord(char) < 0x20:
                return False
            if char == "\\":
                if self.pos >= len(self.text):
                    return True
                escaped = self.text[self.pos]
                self.pos += 1
                if escaped == "u":
                    digits = self.text[self.pos:self.pos + 4]
                    if len(digits) < 4:
                        valid = all(
                            c in "0123456789abcdefABCDEF" for c in digits
                        )
                        self.pos = len(self.text)
                        return valid
                    if not all(c in "0123456789abcdefABCDEF" for c in digits):
                        return False
                    self.pos += 4
                elif escaped not in '"\\/bfnrt':
                    return False
        return True

    def _number(self) -> bool:
        """Consume a numeric prefix and reject impossible continuations."""
        start = self.pos
        while (
            self.pos < len(self.text)
            and self.text[self.pos] in "0123456789+-.eE"
        ):
            self.pos += 1
        token = self.text[start:self.pos]
        if not token:
            return False
        if self.pos == len(self.text):
            return bool(
                re.fullmatch(
                    r"-?(?:0|[1-9][0-9]*)?(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?",
                    token,
                )
            )
        return _NUMBER_RE.fullmatch(token) is not None

    def _literal(self, literal: str) -> bool:
        """Consume a complete or incomplete JSON literal."""
        remaining = self.text[self.pos:]
        common = min(len(remaining), len(literal))
        if remaining[:common] != literal[:common]:
            return False
        self.pos += common
        return True

    def _value(self) -> bool:
        """Consume any JSON value or a valid prefix of one."""
        self._ws()
        if self.pos >= len(self.text):
            return True
        char = self.text[self.pos]
        if char == '"':
            return self._string()
        if char == "{":
            return self._object()
        if char == "[":
            return self._array()
        if char == "t":
            return self._literal("true")
        if char == "f":
            return self._literal("false")
        if char == "n":
            return self._literal("null")
        if char == "-" or char.isdigit():
            return self._number()
        return False

    def _object(self) -> bool:
        """Consume a JSON object or a valid prefix of one."""
        self.pos += 1
        self._ws()
        if self.pos >= len(self.text):
            return True
        if self.text[self.pos] == "}":
            self.pos += 1
            return True
        while True:
            self._ws()
            if self.pos >= len(self.text):
                return True
            if not self._string():
                return False
            self._ws()
            if self.pos >= len(self.text):
                return True
            if self.text[self.pos] != ":":
                return False
            self.pos += 1
            if not self._value():
                return False
            self._ws()
            if self.pos >= len(self.text):
                return True
            if self.text[self.pos] == "}":
                self.pos += 1
                return True
            if self.text[self.pos] != ",":
                return False
            self.pos += 1

    def _array(self) -> bool:
        """Consume a JSON array or a valid prefix of one."""
        self.pos += 1
        self._ws()
        if self.pos >= len(self.text):
            return True
        if self.text[self.pos] == "]":
            self.pos += 1
            return True
        while True:
            if not self._value():
                return False
            self._ws()
            if self.pos >= len(self.text):
                return True
            if self.text[self.pos] == "]":
                self.pos += 1
                return True
            if self.text[self.pos] != ",":
                return False
            self.pos += 1

    def valid_prefix(self) -> bool:
        """Return whether the text can still become one valid JSON value."""
        self._ws()
        if self.pos == len(self.text):
            return True
        if not self._value():
            return False
        self._ws()
        return self.pos == len(self.text)


class SchemaPrefixValidator:
    """Validate JSON prefixes against the function-call schema.

    The generated object has a canonical order: ``name`` then ``parameters``;
    parameter keys follow their definition order. This lets the decoder reject
    unknown keys, invalid function names, wrong value types, invalid enums, and
    missing required keys as soon as the relevant token makes the prefix
    impossible to complete.
    """

    def __init__(
        self,
        text: str,
        definitions: dict[str, FunctionDefinition],
    ) -> None:
        """Create a schema-prefix parser for a candidate continuation."""
        self.text = text
        self.definitions = definitions
        self.pos = 0

    def _ws(self) -> None:
        """Skip JSON whitespace."""
        while self.pos < len(self.text) and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def _string(
        self, allowed: list[str] | None = None
    ) -> tuple[bool, bool, str | None]:
        """Parse a string, checking enum prefixes before the closing quote."""
        if self.pos >= len(self.text) or self.text[self.pos] != '"':
            return False, False, None
        start = self.pos
        self.pos += 1
        escaped = False
        while self.pos < len(self.text):
            char = self.text[self.pos]
            self.pos += 1
            if escaped:
                escaped = False
                if char == "u":
                    digits = self.text[self.pos:self.pos + 4]
                    if len(digits) < 4:
                        if not all(
                            c in "0123456789abcdefABCDEF" for c in digits
                        ):
                            return False, False, None
                        self.pos = len(self.text)
                        raw = self.text[start + 1:self.pos]
                        escaped_values = [
                            json.dumps(item, ensure_ascii=False)[1:-1]
                            for item in allowed or []
                        ]
                        if allowed is not None and not any(
                            item.startswith(raw) for item in escaped_values
                        ):
                            return False, False, None
                        return True, False, None
                    if not all(c in "0123456789abcdefABCDEF" for c in digits):
                        return False, False, None
                    self.pos += 4
                elif char not in '"\\/bfnrt':
                    return False, False, None
                continue
            if char == "\\":
                escaped = True
                continue
            if char == '"':
                raw = self.text[start:self.pos]
                try:
                    value = json.loads(raw)
                except json.JSONDecodeError:
                    return False, False, None
                if allowed is not None and value not in allowed:
                    return False, False, None
                return True, True, value
            if ord(char) < 0x20:
                return False, False, None
        raw_content = self.text[start + 1:]
        if allowed is not None and not any(
            json.dumps(item, ensure_ascii=False)[1:-1].startswith(raw_content)
            for item in allowed
        ):
            return False, False, None
        return True, False, None

    def _value(self, parameter: Any) -> bool:
        """Validate a parameter value or its currently generated prefix."""
        self._ws()
        if self.pos >= len(self.text):
            return True
        expected = parameter.type
        if expected == "string":
            valid, complete, value = self._string(parameter.enum)
            return valid and (not complete or isinstance(value, str))
        if expected in ("number", "integer"):
            start = self.pos
            while (
                self.pos < len(self.text)
                and self.text[self.pos] in "0123456789+-.eE"
            ):
                self.pos += 1
            token = self.text[start:self.pos]
            if not token:
                return False
            integer = expected == "integer"
            pattern = _INTEGER_RE if integer else _NUMBER_RE
            if self.pos == len(self.text):
                if integer:
                    possible = (
                        re.fullmatch(r"-?(?:0|[1-9][0-9]*)?", token)
                        is not None
                    )
                else:
                    number_prefix = (
                        r"-?(?:0|[1-9][0-9]*)?(?:\.[0-9]*)?"
                        r"(?:[eE][+-]?[0-9]*)?"
                    )
                    possible = re.fullmatch(number_prefix, token) is not None
                if parameter.enum is not None:
                    enum_prefixes = [
                        json.dumps(item, allow_nan=False)
                        for item in parameter.enum
                    ]
                    possible = possible and any(
                        item.startswith(token) for item in enum_prefixes
                    )
                return possible
            if pattern.fullmatch(token) is None:
                return False
            try:
                number_value = int(token) if integer else float(token)
            except ValueError:
                return False
            return math.isfinite(number_value) and (
                parameter.enum is None or number_value in parameter.enum
            )
        if expected == "boolean":
            for literal in ("true", "false"):
                remaining = self.text[self.pos:]
                bool_value = literal == "true"
                if literal.startswith(remaining):
                    if (
                        parameter.enum is not None
                        and bool_value not in parameter.enum
                    ):
                        continue
                    self.pos = len(self.text)
                    return True
                if remaining.startswith(literal):
                    self.pos += len(literal)
                    return (
                        parameter.enum is None or bool_value in parameter.enum
                    )
            return False
        if expected in ("object", "array"):
            expected_start = "{" if expected == "object" else "["
            if self.text[self.pos] != expected_start:
                return False
            suffix = self.text[self.pos:]
            try:
                value, consumed = json.JSONDecoder().raw_decode(suffix)
            except json.JSONDecodeError:
                if not JSONPrefixValidator(suffix).valid_prefix():
                    return False
                self.pos = len(self.text)
                return True
            if expected == "object" and not isinstance(value, dict):
                return False
            if expected == "array" and not isinstance(value, list):
                return False
            if parameter.enum is not None and value not in parameter.enum:
                return False
            self.pos += consumed
            return True
        return False

    def _parameters(self, definition: FunctionDefinition) -> bool:
        """Parse the parameter object with known keys and required fields."""
        if self.pos >= len(self.text) or self.text[self.pos] != "{":
            return False
        self.pos += 1
        fields = list(definition.parameters.items())
        required = {name for name, item in fields if item.required}
        seen: set[str] = set()
        last_index = -1
        self._ws()
        if self.pos >= len(self.text):
            return True
        if self.text[self.pos] == "}":
            self.pos += 1
            return not required
        while True:
            self._ws()
            if self.pos >= len(self.text):
                return True
            remaining_names = [
                name for index, (name, _) in enumerate(fields)
                if index > last_index and name not in seen
            ]
            valid, complete, key = self._string(remaining_names)
            if not valid:
                return False
            if not complete:
                return True
            if key is None:
                return False
            names = [name for name, _ in fields]
            if key not in names or key in seen:
                return False
            index = names.index(key)
            if index <= last_index:
                return False
            last_index = index
            seen.add(key)
            self._ws()
            if self.pos >= len(self.text):
                return True
            if self.text[self.pos] != ":":
                return False
            self.pos += 1
            parameter = definition.parameters[key]
            if not self._value(parameter):
                return False
            self._ws()
            if self.pos >= len(self.text):
                return True
            if self.text[self.pos] == "}":
                self.pos += 1
                return required.issubset(seen)
            if self.text[self.pos] != ",":
                return False
            self.pos += 1

    def valid_prefix(self) -> bool:
        """Return whether text can become a schema-compliant function call."""
        self._ws()
        if self.pos == len(self.text):
            return True
        if self.text[self.pos] != "{":
            return False
        self.pos += 1
        self._ws()
        if self.pos >= len(self.text):
            return True
        valid, complete, key = self._string(["name"])
        if not valid:
            return False
        if not complete:
            return True
        self._ws()
        if self.pos >= len(self.text):
            return True
        if self.text[self.pos] != ":":
            return False
        self.pos += 1
        if self.pos >= len(self.text):
            return True
        names = list(self.definitions)
        valid, complete, function_name = self._string(names)
        if not valid:
            return False
        if not complete:
            return True
        if function_name is None:
            return False
        definition = self.definitions[function_name]
        self._ws()
        if self.pos >= len(self.text):
            return True
        if self.text[self.pos] != ",":
            return False
        self.pos += 1
        self._ws()
        if self.pos >= len(self.text):
            return True
        valid, complete, key = self._string(["parameters"])
        if not valid:
            return False
        if not complete:
            return True
        self._ws()
        if self.pos >= len(self.text):
            return True
        if self.text[self.pos] != ":":
            return False
        self.pos += 1
        if self.pos >= len(self.text):
            return True
        if not self._parameters(definition):
            return False
        self._ws()
        if self.pos >= len(self.text):
            return True
        if self.text[self.pos] != "}":
            return False
        self.pos += 1
        self._ws()
        return self.pos == len(self.text)


class ConstrainedDecoder:
    """Generate JSON while masking tokens that violate JSON or its schema."""

    def __init__(self, model: Any, max_new_tokens: int = 256) -> None:
        """Store the SDK model and generation limit."""
        self.model = model
        self.max_new_tokens = max_new_tokens
        self._vocab_ids: list[int] = []
        self._vocab_id_set: set[int] = set()

    def _load_vocab(self) -> None:
        """Load token IDs from the vocabulary file exposed by the SDK."""
        if self._vocab_ids:
            return
        try:
            vocab_path = self.model.get_path_to_vocab_file()
            with open(vocab_path, "r", encoding="utf-8") as file:
                vocab_data = json.load(file)
        except (OSError, json.JSONDecodeError, AttributeError) as exc:
            raise RuntimeError(
                f"Cannot load tokenizer vocabulary: {exc}"
            ) from exc

        vocab: Any = {}
        if isinstance(vocab_data, dict):
            model_data = vocab_data.get("model")
            if (
                isinstance(model_data, dict)
                and isinstance(model_data.get("vocab"), dict)
            ):
                vocab = model_data["vocab"]
            elif isinstance(vocab_data.get("vocab"), dict):
                vocab = vocab_data["vocab"]
            else:
                vocab = vocab_data
        if not isinstance(vocab, dict):
            raise RuntimeError("Unsupported tokenizer vocabulary format")
        self._vocab_ids = sorted(
            token_id for token_id in vocab.values()
            if isinstance(token_id, int) and not isinstance(token_id, bool)
        )
        if not self._vocab_ids:
            raise RuntimeError(f"Empty tokenizer vocabulary: {vocab_path}")
        self._vocab_id_set = set(self._vocab_ids)

    def _decode(self, token_ids: list[int]) -> str:
        """Decode generated token IDs through the SDK's public API."""
        decoded = self.model.decode(token_ids)
        if not isinstance(decoded, str):
            raise RuntimeError("The SDK decode method did not return text")
        return decoded

    def generate_json(
        self,
        prompt: str,
        definitions: dict[str, FunctionDefinition],
    ) -> str:
        """Generate one function call with schema-aware token masking."""
        if not definitions:
            raise ValueError("At least one function definition is required")
        self._load_vocab()
        encoded = self.model.encode(prompt)
        input_ids = (
            encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
        )
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        token_prefix = [int(token_id) for token_id in input_ids]
        generated: list[int] = []
        current_text = ""

        for _ in range(self.max_new_tokens):
            logits = self.model.get_logits_from_input_ids(
                token_prefix + generated
            )
            scores = np.asarray(logits, dtype=float)
            ranked = np.argsort(scores)[::-1]
            masked_logits = np.full(len(scores), -np.inf, dtype=float)
            selected: int | None = None
            selected_text = current_text
            for raw_token_id in ranked:
                token_id = int(raw_token_id)
                if token_id not in self._vocab_id_set:
                    continue
                if not np.isfinite(scores[token_id]):
                    continue
                candidate = self._decode(generated + [token_id])
                if (
                    not candidate.startswith(current_text)
                    or candidate == current_text
                ):
                    continue
                if not JSONPrefixValidator(candidate).valid_prefix():
                    continue
                if not SchemaPrefixValidator(
                    candidate, definitions
                ).valid_prefix():
                    continue
                masked_logits[token_id] = scores[token_id]
                selected_text = candidate
                break
            if np.all(np.isneginf(masked_logits)):
                raise RuntimeError(
                    "No next token satisfies JSON and function "
                    "schema constraints."
                )
            selected = int(np.argmax(masked_logits))
            generated.append(selected)
            current_text = selected_text
            try:
                parsed = json.loads(current_text)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return current_text
        raise RuntimeError(
            "Maximum generation length reached before a valid function call "
            "was completed."
        )
