*This project has been created as part of the 42 curriculum by kchibukh.*

# Call Me Maybe

## Description

**Call Me Maybe** is a project focused on understanding and implementing Function Calling in Large Language Models (LLMs).

The goal of this project is to develop a Python application that translates natural language prompts into structured function calls using a small language model (Qwen3-0.6B).

Given a user prompt, the application must identify the appropriate function, extract its required arguments, and generate a valid JSON representation of the function call.

The main challenge is implementing **Constrained Decoding**, which guarantees that the generated output follows a specific JSON structure and respects the expected parameter types.

Instead of relying only on prompting the language model to generate valid JSON, this project controls token generation step by step.

## Features

- Natural language prompt processing.
- Function selection using Qwen3-0.6B.
- Automatic extraction of function arguments.
- Schema-aware JSON generation.
- Constrained decoding for reliable output generation.
- Pydantic-based data validation.
- Input and output JSON file handling.
- Error handling and input validation.

## Instructions

### Requirements

- Python 3.10 or higher
- uv package manager
- Git

### Installation

Clone the repository:

```bash
git clone <repository_url>
cd call_me_maybe
```

Install project dependencies:

```bash
uv sync
```

### Execution

Run the application:

```bash
uv run python -m src
```

You can also specify custom input, output, and function definition files:

```bash
uv run python -m src \
    --functions_definition <function_definition_file> \
    --input <input_file> \
    --output <output_file>
```

### Makefile Commands

| Command | Description |
|---|---|
| `make install` | Install dependencies |
| `make run` | Run the application |
| `make debug` | Run the application in debug mode |
| `make clean` | Remove temporary files |
| `make lint` | Run flake8 and mypy |
| `make lint-strict` | Run strict code checks |

## Project Structure

```text
call_me_maybe/
│
├── src/
│   ├── __init__.py
│   ├── __main__.py
│   ├── main.py
│   ├── models.py
│   ├── file_handler.py
│   ├── function_selector.py
│   ├── constrained_decoder.py
│   └── generator.py
│
├── llm_sdk/
│
├── data/
│   ├── input/
│   │   ├── functions_definition.json
│   │   └── function_calling_tests.json
│   │
│   └── output/
│
