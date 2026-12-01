*This project has been created as part of the 42 curriculum by kchibukh.*

# Call Me Maybe

## Description

Call Me Maybe converts natural-language requests into structured function calls.
It uses the supplied `Small_LLM_Model` SDK and defaults to
`Qwen/Qwen3-0.6B`. The language model selects a function from definitions loaded
at runtime and extracts its arguments. The selected function is not executed.

Every output item contains exactly three fields: `prompt`, `name`, and
`parameters`.

## Instructions

### Requirements

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/)
- Internet access on the first run to download the model files

### Installation

```bash
uv sync
```

The supplied `llm_sdk` package is installed from the local `llm_sdk/` directory.
Application code uses only its documented public methods. Do not modify the
provided SDK for normal project use.

### Run

Run with the default input and output paths:

```bash
uv run python -m src
```

Choose custom files:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

The default model is `Qwen/Qwen3-0.6B`. `--model` and `--device` can be used
to select another compatible model or device, but compatibility with the
default model must be preserved.

### Makefile

| Command | Purpose |
|---|---|
| `make install` | Install locked dependencies with `uv sync` |
| `make run` | Run the application |
| `make debug` | Run the application under `pdb` |
| `make clean` | Remove Python and tool caches |
| `make lint` | Run the mandatory flake8 and mypy checks |
| `make lint-strict` | Run flake8 and strict mypy checks |

### Input and output

`data/input/functions_definition.json` contains an array of function
definitions. Each definition has a `name`, `description`, `parameters`, and
optional `returns` object. Parameter types are `string`, `number`, `integer`,
`boolean`, `object`, or `array`. Parameters may also declare `required` and
`enum` constraints.

`data/input/function_calling_tests.json` contains an array of objects with a
non-empty `prompt` string.

The output is a JSON array. Each item has exactly the following structure:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {"a": 2.0, "b": 3.0}
}
```

By default, the output is written to `data/output/function_calls.json`. The
output directory is created at runtime and is excluded from version control.

## Constrained decoding algorithm

1. **Load schemas and prompts.** Pydantic validates the function definitions
   and input prompts before model inference begins.
2. **Build the model prompt.** The selector supplies the user request and all
   function names, descriptions, parameter types, required flags, and enum
   constraints. Function selection is performed by the LLM; there is no
   keyword-based function-selection fallback.
3. **Tokenize and obtain logits.** The prompt is encoded with the SDK's public
   `encode` method. At each generation step, the decoder calls
   `get_logits_from_input_ids` to obtain scores for the next token.
4. **Inspect candidate tokens.** Candidate IDs are ranked by their logits and
   decoded through the SDK's public `decode` method. The decoder checks each
   candidate continuation before accepting it.
5. **Apply JSON constraints.** `JSONPrefixValidator` rejects a token if the
   generated text can no longer be completed into one syntactically valid JSON
   value. This check is repeated after every accepted token.
6. **Apply function-schema constraints.** `SchemaPrefixValidator` checks the
   root keys, available function names, parameter keys, required parameters,
   declared JSON value types, and enum values while the output is being
   generated. Invalid candidates are skipped, which is equivalent to masking
   their logits to negative infinity for greedy token selection. The output
   uses a canonical key order: `name`, then `parameters`; parameter keys follow
   the order in their function definition.
7. **Validate and write.** The completed JSON is parsed and validated again
   with Pydantic before the original prompt is attached and the result is
   written as UTF-8 JSON with non-finite numbers disallowed.

The function definitions describe `object` and `array` parameters only by their
container type, without nested property schemas. For those parameter types,
the incremental decoder checks JSON syntax and the declared container type;
it cannot enforce nested property constraints that are not present in the
input definition format.

## Design decisions

- Function definitions are loaded at runtime; function names and parameter
  schemas are not hardcoded in the selector.
- The LLM chooses the function and extracts arguments. Pydantic validates the
  model's result but does not choose a function.
- The decoder uses the supplied SDK's public methods and does not access its
  private attributes or methods.
- The output schema is intentionally small and exact: `prompt`, `name`, and
  `parameters` only.
- Canonical key ordering makes schema-aware prefix validation deterministic.
- File operations use context managers, UTF-8, and clear application errors.

## Testing strategy

The test suite covers JSON-prefix parsing, schema-aware prefix acceptance and
rejection, a fake-SDK decoder generation run, Pydantic validation, required and
unexpected parameters, strict input types, non-finite numbers, and JSON file
operations. Run it in a development environment with pytest installed:

```bash
python -m pytest -q
```

The provided input set currently contains 11 prompts and 5 function
definitions. A full inference run should be performed with the target model:

```bash
uv run python -m src
```

Check that every generated item has the exact output keys, that the selected
function exists, and that all parameter values match its definition. Accuracy
and elapsed time have not been measured in this development environment, so
no performance figures are claimed. The subject's targets are at least 90%
correct function selection and argument extraction, 100% schema-valid JSON,
and completion of the prompt set in under five minutes on standard hardware.

## Challenges and limitations

The main challenge is constraining a small language model without relying on a
prompt alone. Candidate tokens are checked against both JSON syntax and the
selected function's schema before acceptance. The decoder also requires the
model to follow the canonical key order described above; a model continuation
that uses another key order is rejected and generation fails clearly rather
than silently writing a malformed call.

The real Qwen3-0.6B inference path, accuracy, and runtime still need to be
verified on the machine used for evaluation. Model downloads and the complete
inference run could not be performed in the isolated development environment.

## Resources

- [Pydantic documentation](https://docs.pydantic.dev/)
- [Python `json` documentation](https://docs.python.org/3/library/json.html)
- [Python `argparse` documentation](https://docs.python.org/3/library/argparse.html)
- [uv documentation](https://docs.astral.sh/uv/)
- The supplied `llm_sdk` package
- The 42 `Call Me Maybe` subject, version 1.7

### Use of AI

AI assistance was used to review the project against the subject, identify
implementation gaps, improve validation and error handling, add and review
tests, and help write the documentation. The student must review, run, and
understand the final implementation. Model accuracy and runtime measurements
must be collected locally rather than inferred from AI-generated examples.
