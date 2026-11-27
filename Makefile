.PHONY: install run test lint typecheck clean

install:
	uv sync

run:
	uv run python -m src

test:
	uv run pytest -q

lint:
	uv run flake8 src tests

typecheck:
	uv run mypy src

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache __pycache__ src/__pycache__ tests/__pycache__
