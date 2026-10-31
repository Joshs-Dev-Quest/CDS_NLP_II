.DEFAULT_GOAL := help

# --- Detect uv ----------------------------------------------------------
# Use uv if available, otherwise fall back to plain python3 + venv.
UV := $(shell command -v uv 2>/dev/null)
ifdef UV
  UV_CMD = uv
  SYNC_CMD = uv sync --locked
  RUN_CMD = uv run --locked
else
  UV_CMD =
  SYNC_CMD = python3 -m venv .venv && .venv/bin/pip install --upgrade pip && .venv/bin/pip install -r requirements-dev.txt
  RUN_CMD = .venv/bin/python -m
endif

.PHONY: help setup doctor up run status logs down lint format test test-integration

help:
	@printf '%s\n' \
		'Usage: make <target>' \
		'' \
		'  help              Show available commands (default)' \
		'  setup             Bootstrap the environment (uv or venv)' \
		'  env-setup         Create .env from .env.example if it does not exist' \
		'  doc               Start local documentation webpage with Zensical' \
		'  doctor            Check Docker, local settings and the MLflow port' \
		'  up                Build and start PostgreSQL and MLflow; wait until healthy' \
		'  run               Build and run the app once, starting required services' \
		'  status            Show service status and ports' \
		'  logs              Follow MLflow logs (Ctrl+C exits the log view)' \
		'  down              Remove containers while keeping persistent volumes' \
		'  lint              Check Python code with Ruff without changing files' \
		'  format            Format Python code with Ruff' \
		'  test              Run pytest, skipping Docker integration tests' \
		'  test-integration  Run Docker integration tests with isolated test resources'

setup:
ifdef UV_CMD
	uv sync --locked
else
	@if [ ! -d .venv ]; then python3 -m venv .venv; fi
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements-dev.txt
endif
	@printf '%s\n' 'Environment ready.'

env-setup:
	@if [ -e .env ] || [ -L .env ]; then \
		printf '%s\n' '.env already exists; left unchanged.'; \
	else \
		(umask 077; cp .env.example .env) && \
		printf '%s\n' '.env created. Set POSTGRES_PASSWORD before starting the database.'; \
	fi

doctor:
	@sh scripts/doctor.sh

up:
	docker compose up -d --build --wait mlflow

run:
	docker compose run --rm --build app

status:
	docker compose ps

logs:
	docker compose logs -f mlflow

down:
	docker compose down

lint:
	uv run --locked ruff check .

format:
	uv run --locked ruff format .

test:
	uv run --locked pytest

test-integration:
	uv run --locked pytest --run-integration -s

doc:
	zensical serve
