#!/usr/bin/env bash
set -euo pipefail

# Run `uv sync --frozen --group dev` first to set up/update the environment.
uv run --frozen --no-build --no-sync ruff check custom_components/ tests/ --fix && \
uv run --frozen --no-build --no-sync ruff format --check custom_components/ tests/ && \
uv run --frozen --no-build --no-sync python -m pyright custom_components/ tests/ && \
uv run --frozen --no-build --no-sync pytest -q --cov --cov-report=term
