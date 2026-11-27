from __future__ import annotations

import json
import math
from typing import Any


class JSONPrefixValidator:
    """Small recursive-descent parser that accepts valid or incomplete JSON prefixes."""

    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def _ws(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos] in " \\t\\r\\n":
            self.pos += 1

    def _string(self) -> bool:
        if self.pos >= len(self.text) or self.text[self.pos] != '"':
            return False
        self.pos += 1
        while self.pos < len(self.text):
            char = self.text[self.pos]
            self.pos += 1
            if char == '"':
                return True
            if ord(char) < 32:
                return False
            if char == "\\\\":
                if self.pos >= len(self.text):
                    return True
                escaped = self.text[self.pos]
                self.pos += 1
                if escaped == "u":
                    remaining = self.text[self.pos:self.pos + 4]
                    if len(remaining) < 4:
                        return all(c in "0123456789abcdefABCDEF" for c in remaining)
                    if not all(c in "0123456789abcdefABCDEF" for c in remaining):
                        return False
                    self.pos += 4
                elif escaped not in '"\\\\/bfnrt':
                    return False
        return True

    def _number(self) -> bool:
        start = self.pos
        if self.pos < len(self.text) and self.text[self.pos] == "-":
            self.pos += 1
        if self.pos < len(self.text) and self.text[self.pos] == "0":
            self.pos += 1
        else:
            while self.pos < len(self.text) and self.text[self.pos].isdigit():
                self.pos += 1
        if self.pos < len(self.text) and self.text[self.pos] == ".":
            self.pos += 1
            while self.pos < len(self.text) and self.text[self.pos].isdigit():
                self.pos += 1
        if self.pos < len(self.text) and self.text[self.pos] in "eE":
            self.pos += 1
            if self.pos < len(self.text) and self.text[self.pos] in "+-":
                self.pos += 1
            while self.pos < len(self.text) and self.text[self.pos].isdigit():
                self.pos += 1
        return self.pos > start

    def _literal(self, literal: str) -> bool:
        remaining = self.text[self.pos:]
        common = min(len(remaining), len(literal))
        if remaining[:common] != literal[:common]:
            return False
        self.pos += min(len(remaining), len(literal))
        return True

    def _value(self) -> bool:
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
        self._ws()
        if self.pos == len(self.text):
            return True
        if not self._value():
            return False
        self._ws()
        return self.pos == len(self.text)


class ConstrainedDecoder:
    """Greedy token generation with a JSON-prefix constraint.

    The model's logits are retained only for vocabulary tokens that keep the
    generated text inside the JSON grammar. Final schema validation is performed
    separately before a result is accepted.
    """

    def __init__(self, model: Any, max_new_tokens: int = 256):
        self.model = model
        self.max_new_tokens = max_new_tokens
        self._token_text: dict[int, str] = {}
        self._vocab_ids: list[int] = []

    def _load_vocab(self) -> None:
        if self._vocab_ids:
            return
        vocab_path = self.model.get_path_to_vocab_file()
        with open(vocab_path, "r", encoding="utf-8") as file:
            vocab_data = json.load(file)
        vocab: dict[str, int] = {}
        if isinstance(vocab_data, dict):
            if isinstance(vocab_data.get("model"), dict):
                candidate = vocab_data["model"].get("vocab", {})
                if isinstance(candidate, dict):
                    vocab = candidate
            if not vocab:
                candidate = vocab_data.get("vocab", vocab_data)
                if isinstance(candidate, dict):
                    vocab = candidate
        for token, token_id in vocab.items():
            if isinstance(token_id, int):
                self._token_text[token_id] = token
        if not self._token_text:
            raise ValueError(f"Unsupported or empty vocabulary format: {vocab_path}")
        self._vocab_ids = list(self._token_text)

    def _decode(self, token_ids: list[int]) -> str:
        return self.model.decode(token_ids)

    def generate_json(self, prompt: str, stop_text: str = "") -> str:
        self._load_vocab()
        encoded = self.model.encode(prompt)
        input_ids = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        input_ids = [int(token_id) for token_id in input_ids]
        generated: list[int] = []
        current_text = ""
        for _ in range(self.max_new_tokens):
            logits = self.model.get_logits_from_input_ids(input_ids + generated)
            ranked = sorted(self._vocab_ids, key=lambda idx: logits[idx], reverse=True)
            selected = None
            for token_id in ranked[: min(len(ranked), 1200)]:
                candidate_text = self._decode(generated + [token_id])
                if not candidate_text.startswith(current_text):
                    continue
                suffix = candidate_text[len(current_text):]
                if JSONPrefixValidator(current_text + suffix).valid_prefix():
                    selected = token_id
                    current_text += suffix
                    break
            if selected is None:
                raise RuntimeError("Constrained decoding found no valid next token")
            generated.append(selected)
            if stop_text and stop_text in current_text:
                current_text = current_text.split(stop_text, 1)[0]
            try:
                parsed = json.loads(current_text)
                if isinstance(parsed, dict):
                    return current_text
            except json.JSONDecodeError:
                pass
        raise RuntimeError("Maximum generation length reached before completing JSON")
