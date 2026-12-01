"""Command-line entry point for the Call Me Maybe project."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

from src.file_handler import (
    InputFileError,
    load_definitions,
    load_prompts,
    write_calls,
)
from src.generator import FunctionCallGenerator


DEFAULT_DEFINITIONS = "data/input/functions_definition.json"
DEFAULT_INPUT = "data/input/function_calling_tests.json"
DEFAULT_OUTPUT = "data/output/function_calls.json"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def parse_args() -> argparse.Namespace:
    """Parse command-line options and their default paths."""
    parser = argparse.ArgumentParser(
        description=(
            "Convert natural-language prompts into constrained function calls."
        )
    )
    parser.add_argument(
        "--functions_definition",
        default=DEFAULT_DEFINITIONS,
        help="Path to the function definitions JSON file.",
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help="Path to the prompts JSON file.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Path to the output JSON file.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model identifier (default: Qwen/Qwen3-0.6B).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional model device, for example cpu or cuda.",
    )
    return parser.parse_args()


def load_llm(model_name: str, device: str | None) -> Any:
    """Load the provided public SDK wrapper without using its internals."""
    try:
        from llm_sdk import Small_LLM_Model
    except ImportError as exc:
        raise RuntimeError(
            "Cannot import Small_LLM_Model from llm_sdk. "
            "Run 'uv sync' and verify the provided SDK is present."
        ) from exc
    try:
        return Small_LLM_Model(model_name=model_name, device=device)
    except Exception as exc:
        raise RuntimeError(f"Cannot load model '{model_name}': {exc}") from exc


def main() -> int:
    """Run the full input-to-function-call pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    args = parse_args()
    try:
        definitions = load_definitions(args.functions_definition)
        prompts = load_prompts(args.input)
        if not prompts:
            write_calls(args.output, [])
            logging.info(
                "No prompts found. Empty output written to %s.", args.output
            )
            return 0

        logging.info("Loading model %s...", args.model)
        model = load_llm(args.model, args.device)
        generator = FunctionCallGenerator(model, definitions)
        results: list[dict[str, Any]] = []
        for index, item in enumerate(prompts, start=1):
            logging.info("Processing prompt %d/%d", index, len(prompts))
            results.append(generator.generate(item.prompt))

        write_calls(args.output, results)
        logging.info(
            "Wrote %d function calls to %s", len(results), args.output
        )
        return 0
    except (InputFileError, ValueError, RuntimeError, OSError) as exc:
        logging.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        logging.error("Interrupted by user.")
        return 130
    except Exception as exc:
        logging.exception("Unexpected error: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
