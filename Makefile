.PHONY: install test lint format typecheck check db-up db-migrate smoke

install:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy

check: lint typecheck test

db-up:
	docker compose up -d db

db-migrate:
	uv run tipeval db migrate

# Offline end-to-end run with fake models (no API keys, no cost).
smoke:
	uv run tipeval ask --config configs/smoke-fake.yaml "Yatan hastada pozisyon ne sıklıkla değiştirilmeli?"
