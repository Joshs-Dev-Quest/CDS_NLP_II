.DEFAULT_GOAL := help
MLFLOW_PORT ?= 5000

# Review export conversion paths on Palladium.
REVIEW_CSV ?= $(HOME)/../../scratch/NLP-MapVerse/transfer/resolved_questions.csv
REVIEW_IMAGE_DIR ?= $(HOME)/../../scratch/NLP-MapVerse/data/imgs
REVIEW_OUTPUT_DIR ?= data/processed/prepared-test
REVIEW_ORIGINALS_CSV ?= data/original_questions.csv
REVIEW_VARIANTS_CSV ?= data/variant_questions.csv
EXPERIMENT_NAME ?= map-vqa-test
EXPERIMENT_TRACKING_URI ?= http://127.0.0.1:$(MLFLOW_PORT)
RUN_DIR ?=

# --- Detect uv ----------------------------------------------------------
# Use uv if available, otherwise fall back to plain python3 + venv.
UV := $(shell command -v uv 2>/dev/null)
ifdef UV
  UV_CMD = uv
  SYNC_CMD = uv sync --locked
  RUN_CMD = uv run --locked
  PYTHON_CMD = uv run --locked python
  TRACKING_PYTHON_CMD = uv run --locked --group tracking python
else
  UV_CMD =
  SYNC_CMD = python3 -m venv .venv && .venv/bin/pip install --upgrade pip && .venv/bin/pip install --group dev
  RUN_CMD = .venv/bin/python -m
  PYTHON_CMD = .venv/bin/python
  TRACKING_PYTHON_CMD = .venv/bin/python
endif

.PHONY: help setup env-setup sync export_req doc mlflow doctor up run status logs down lint format test test-integration test-infrastructure test-mlflow-integration convert-data sbatch-experiment original-accuracy original-accuracy-local

help:
	@printf '%s\n' \
		'Usage: make <target>' \
		'' \
		'  help              Show available commands (default)' \
		'  setup             Bootstrap the environment (uv or venv)' \
		'  env-setup         Create .env from .env.example if it does not exist' \
		'  sync              Sync dependencies from the lockfile' \
		'  convert-data      Convert the Scratch review export into pipeline CSVs' \
		'  sbatch-experiment Submit both models with converted data and MLflow tracking' \
		'  evaluate          Evaluate all metrics and log to MLflow (RUN_DIR=...)' \
		'  evaluate-local    Evaluate all metrics without MLflow (RUN_DIR=...)' \
		'  original-accuracy Evaluate saved originals and log to MLflow (RUN_DIR=...)' \
		'  original-accuracy-local Evaluate saved originals locally without MLflow (RUN_DIR=...)' \
		'  export_req        Regenerate requirements*.txt from uv.lock (uv needed)' \
		'  doc               Start local documentation webpage with Zensical' \
		'  mlflow            Start local MLflow server (MLFLOW_PORT=5000 by default)' \
		'  doctor            Check Docker, local settings and the MLflow port' \
		'  up                Build and start PostgreSQL and MLflow; wait until healthy' \
		'  run               Build and run the app once, starting required services' \
		'  status            Show service status and ports' \
		'  logs              Follow MLflow logs (Ctrl+C exits the log view)' \
		'  down              Remove containers while keeping persistent volumes' \
		'  lint              Check Python code with Ruff without changing files' \
		'  format            Format Python code with Ruff' \
		'  test              Run pytest, skipping server integration tests' \
		'  test-mlflow-integration  Test tracking with temporary local MLflow and fake adapters' \
		'  test-integration  Run MLflow integration tests with isolated test resources' \
		'  test-infrastructure  Also check Docker ports and data persistence' \
		'  review-server     Start the potato review service-server. Default: http://localhost:8001'

setup:
ifdef UV_CMD
	uv sync --locked
else
	@if [ ! -d .venv ]; then python3 -m venv .venv; fi
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install --group dev
endif
	@printf '%s\n' 'Environment ready.'

env-setup:
	@if [ -e .env ] || [ -L .env ]; then \
		printf '%s\n' '.env already exists; left unchanged.'; \
	else \
		(umask 077; cp .env.example .env) && \
		printf '%s\n' '.env created. Set POSTGRES_PASSWORD before starting the database.'; \
	fi

sync:
	${SYNC_CMD}

convert-data:
	$(PYTHON_CMD) scripts/import_reviewed.py \
		--resolved-csv "$(REVIEW_CSV)" \
		--originals-csv "$(REVIEW_ORIGINALS_CSV)" \
		--variants-csv "$(REVIEW_VARIANTS_CSV)" \
		--image-dir "$(REVIEW_IMAGE_DIR)" \
		--output-dir "$(REVIEW_OUTPUT_DIR)"

sbatch-experiment:
	sbatch scripts/run_experiment.sh \
		--questions-csv "$(REVIEW_OUTPUT_DIR)/original_questions.csv" \
		--variants-csv "$(REVIEW_OUTPUT_DIR)/question_variants.csv" \
		--image-dir "$(REVIEW_IMAGE_DIR)" \
		--tracking-uri "$(EXPERIMENT_TRACKING_URI)" \
		--experiment-name "$(EXPERIMENT_NAME)"

original-accuracy:
	@test -n "$(RUN_DIR)" || { echo 'Use: make original-accuracy RUN_DIR=runs/pilot-JOBID' >&2; exit 2; }
	$(TRACKING_PYTHON_CMD) scripts/evaluate_original_accuracy.py \
		--run-dir "$(RUN_DIR)" \
		--questions-csv "$(REVIEW_OUTPUT_DIR)/original_questions.csv" \
		--log-mlflow --tracking-uri "$(EXPERIMENT_TRACKING_URI)"

original-accuracy-local:
	@test -n "$(RUN_DIR)" || { echo 'Use: make original-accuracy-local RUN_DIR=runs/pilot-JOBID' >&2; exit 2; }
	$(PYTHON_CMD) scripts/evaluate_original_accuracy.py \
		--run-dir "$(RUN_DIR)" \
		--questions-csv "$(REVIEW_OUTPUT_DIR)/original_questions.csv"

export_req:
	@command -v uv >/dev/null || (printf '%s\n' 'uv is required to export requirements files.'; exit 1)
	uv export --locked --no-default-groups --no-emit-project --format requirements-txt -o requirements.txt
	uv export --locked --no-default-groups --group dev --no-emit-project --format requirements-txt -o requirements-dev.txt
	uv export --locked --no-default-groups --group docs --no-emit-project --format requirements-txt -o requirements-docs.txt
	@printf '%s\n' 'Exported requirements.txt, requirements-dev.txt, requirements-docs.txt'

mlflow:
	MLFLOW_PORT="$(MLFLOW_PORT)" bash scripts/start_mlflow.sh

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
	$(RUN_CMD) ruff check .

format:
	$(RUN_CMD) ruff format .

test:
	$(RUN_CMD) pytest

test-integration:
	$(RUN_CMD) pytest --run-integration -s

test-mlflow-integration:
	UV_PROJECT_ENVIRONMENT=.venv-mlflow-test uv run --locked --group tracking-server pytest --run-mlflow-integration tests/integration/test_mlflow.py -v

test-infrastructure:
	$(RUN_CMD) pytest --run-infrastructure -s

doc:
	$(RUN_CMD) zensical serve

review-server:
	@./tools/potato-review/start.sh

.PHONY: evaluate evaluate-local
evaluate:
	@test -n "$(RUN_DIR)" || { echo 'Use: make evaluate RUN_DIR=runs/pilot-JOBID' >&2; exit 2; }
	$(TRACKING_PYTHON_CMD) scripts/evaluate_metrics.py --run-dir "$(RUN_DIR)" \
		--questions-csv "$(REVIEW_OUTPUT_DIR)/original_questions.csv" \
		--variants-csv "$(REVIEW_OUTPUT_DIR)/question_variants.csv" \
		--log-mlflow --tracking-uri "$(EXPERIMENT_TRACKING_URI)"

evaluate-local:
	@test -n "$(RUN_DIR)" || { echo 'Use: make evaluate-local RUN_DIR=runs/pilot-JOBID' >&2; exit 2; }
	$(PYTHON_CMD) scripts/evaluate_metrics.py --run-dir "$(RUN_DIR)" \
		--questions-csv "$(REVIEW_OUTPUT_DIR)/original_questions.csv" \
		--variants-csv "$(REVIEW_OUTPUT_DIR)/question_variants.csv"
