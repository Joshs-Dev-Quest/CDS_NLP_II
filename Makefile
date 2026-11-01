.DEFAULT_GOAL := help

.PHONY: help setup doctor up run status logs down lint format test test-integration test-infrastructure

help:
	@printf '%s\n' \
		'Usage: make <target>' \
		'' \
		'  help              Show available commands (default)' \
		'  setup             Create .env from .env.example if it does not exist' \
		'  doctor            Check Docker, local settings and the MLflow port' \
		'  up                Build and start PostgreSQL and MLflow; wait until healthy' \
		'  run               Build and run the app once, starting required services' \
		'  status            Show service status and ports' \
		'  logs              Follow MLflow logs (Ctrl+C exits the log view)' \
		'  down              Remove containers while keeping persistent volumes' \
		'  lint              Check Python code with Ruff without changing files' \
		'  format            Format Python code with Ruff' \
		'  test              Run pytest, skipping Docker integration tests' \
		'  test-integration  Run MLflow integration tests with isolated test resources' \
		'  test-infrastructure  Also check Docker ports and data persistence'

setup:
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

test-infrastructure:
	uv run --locked pytest --run-infrastructure -s
