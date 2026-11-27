from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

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
    parser = argparse.ArgumentParser(
        description="Convert natural-language prompts into constrained function calls."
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
        help="Hugging Face model name (default: Qwen/Qwen3-0.6B).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional model device, for example cpu or cuda.",
    )
    return parser.parse_args()


def load_llm(model_name: str, device: str | None):
    try:
        from llm_sdk import Small_LLM_Model
    except ImportError as exc:
        raise RuntimeError(
            "Cannot import Small_LLM_Model from llm_sdk. "
            "Make sure the provided llm_sdk package is installed."
        ) from exc
    return Small_LLM_Model(model_name=model_name, device=device)


def main() -> int:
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
            logging.info("No prompts found. Empty output written to %s.", args.output)
            return 0
        logging.info("Loading model %s...", args.model)
        model = load_llm(args.model, args.device)
        generator = FunctionCallGenerator(model, definitions)
        results = []
        for index, item in enumerate(prompts, start=1):
            logging.info("Processing prompt %d/%d", index, len(prompts))
            results.append(generator.generate(item.prompt))
        write_calls(args.output, results)
        logging.info("Wrote %d function calls to %s", len(results), args.output)
        return 0
    except (InputFileError, ValueError, RuntimeError, OSError) as exc:
        logging.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        logging.error("Interrupted by user.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
