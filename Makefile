.DEFAULT_GOAL := help
PROJECT_ROOT := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
CONFIG ?= $(PROJECT_ROOT)/configs/workflow.toml
WORKFLOW_CONFIG_ARG = --workflow-config "$(CONFIG)"
# Existing make NAME=value and shell overrides are resolved in Python.
export REVIEW_CSV REVIEW_IMAGE_DIR REVIEW_OUTPUT_DIR REVIEW_ORIGINALS_CSV REVIEW_VARIANTS_CSV
export EXPERIMENT_NAME EXPERIMENT_TRACKING_URI EXPERIMENT_MODE MLFLOW_TRACKING_URI MLFLOW_PORT
RUN_DIR ?=
RUN_ID ?=
CHECK ?= syntax
QUESTIONS_CSV ?=
VARIANTS_CSV ?=
EVALUATION_CSV_ARGS = $(if $(QUESTIONS_CSV),--questions-csv "$(QUESTIONS_CSV)")
EVALUATION_VARIANT_ARGS = $(if $(VARIANTS_CSV),--variants-csv "$(VARIANTS_CSV)")

# --- Detect uv ----------------------------------------------------------
UV := $(shell command -v uv 2>/dev/null)
ifdef UV
  UV_CMD = uv
  SYNC_CMD = uv sync --locked
  RUN_CMD = uv run --project "$(PROJECT_ROOT)" --locked
  PYTHON_CMD = $(RUN_CMD) python
  TRACKING_PYTHON_CMD = $(RUN_CMD) --group tracking python
else
  UV_CMD =
  SYNC_CMD = python3 -m venv .venv && .venv/bin/pip install --upgrade pip && .venv/bin/pip install --group dev
  RUN_CMD = .venv/bin/python -m
  PYTHON_CMD = "$(PROJECT_ROOT)/.venv/bin/python"
  TRACKING_PYTHON_CMD = $(PYTHON_CMD)
endif

.PHONY: help \
        config-init config-check setup env-setup sync export_req convert-data \
        sbatch-experiment resume-workflow evaluate evaluate-local \
        original-accuracy original-accuracy-local \
        review-server \
        mlflow mlflow-tunnel mlflow-check \
        doc \
        lint format test test-integration test-mlflow-integration test-infrastructure \
        doctor up run status logs down

# ---------------------------------------------------------------------------
# Help
# ---------------------------------------------------------------------------
help:
	@printf '%s\n' \
		'Usage: make <target>' \
		'       make <target> CONFIG=/path/to/config.toml' \
		'       make evaluate RUN_DIR=... | RUN_ID=...' \
		'' \
		'Setup' \
		'  config-init       Create configs/workflow.toml without overwriting' \
		'  config-check      Validate config (CHECK=syntax|convert|experiment|evaluation|server)' \
		'  setup             Bootstrap the environment (uv or venv)' \
		'  env-setup         Create .env from .env.example if missing' \
		'  sync              Sync dependencies from the lockfile' \
		'' \
		'Data' \
		'  convert-data      Convert the review export into pipeline CSVs' \
		'' \
		'Experiment' \
		'  sbatch-experiment Submit both models with converted data and MLflow tracking' \
		'  resume-workflow   Retry saved evaluation and publication (RUN_DIR=...)' \
		'  evaluate          Evaluate all metrics and log to MLflow (RUN_DIR=... or RUN_ID=...)' \
		'  evaluate-local    Evaluate all metrics without MLflow (RUN_DIR=...)' \
		'  original-accuracy Evaluate saved originals and log to MLflow (RUN_DIR=...)' \
		'  original-accuracy-local  Evaluate saved originals locally (RUN_DIR=...)' \
		'' \
		'Review' \
		'  review-server     Start the Potato review server (default http://localhost:8001)' \
		'  merge-question    Merge the original and variant question (adjust paths in scripts/data/merging_orig_n_variant_csv.py)' \
		'' \
		'MLflow' \
		'  mlflow            Start local MLflow server with the configured port' \
		'  mlflow-tunnel     Open the configured SSH tunnel to MLflow' \
		'  mlflow-check      Check client HTTP tracking and artifact upload/download' \
		'' \
		'Documentation' \
		'  doc               Start local documentation webpage with Zensical' \
		'  export_req        Regenerate requirements*.txt from uv.lock (uv needed)' \
		'' \
		'Development' \
		'  lint              Check Python code with Ruff' \
		'  format            Format Python code with Ruff' \
		'  test              Run pytest, skipping server integration tests' \
		'  test-integration  Run MLflow integration tests' \
		'  test-mlflow-integration  Local MLflow + fake adapters integration test' \
		'  test-infrastructure  Also check Docker ports and data persistence' \
		'' \
		'Infrastructure' \
		'  doctor            Check Docker, local settings and the MLflow port' \
		'  up                Build and start PostgreSQL and MLflow' \
		'  run               Build and run the app once' \
		'  status            Show service status and ports' \
		'  logs              Follow MLflow logs' \
		'  down              Remove containers (keep volumes)'

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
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

config-init:
	$(PYTHON_CMD) -m nlp_project.workflow_commands config-init $(WORKFLOW_CONFIG_ARG)

config-check:
	$(PYTHON_CMD) -m nlp_project.workflow_commands config-check $(WORKFLOW_CONFIG_ARG) \
		--use "$(CHECK)" $(if $(RUN_DIR),--run-dir "$(RUN_DIR)") \
		$(EVALUATION_CSV_ARGS) $(EVALUATION_VARIANT_ARGS)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
convert-data:
	$(PYTHON_CMD) "$(PROJECT_ROOT)/scripts/data/import_reviewed.py" $(WORKFLOW_CONFIG_ARG)

# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------
sbatch-experiment:
	$(PYTHON_CMD) -m nlp_project.workflow_commands submit $(WORKFLOW_CONFIG_ARG)

resume-workflow:
	@test -n "$(RUN_DIR)" || { echo 'Use: make resume-workflow RUN_DIR=/path/to/run' >&2; exit 2; }
	$(TRACKING_PYTHON_CMD) -m nlp_project.workflow_commands resume $(WORKFLOW_CONFIG_ARG) --run-dir "$(RUN_DIR)"

evaluate:
	@test -n "$(RUN_DIR)$(RUN_ID)" || { echo 'Use: make evaluate RUN_DIR=/path/to/run or RUN_ID=mlflow-run-id' >&2; exit 2; }
	$(TRACKING_PYTHON_CMD) "$(PROJECT_ROOT)/scripts/evaluation/evaluate_metrics.py" $(WORKFLOW_CONFIG_ARG) \
		$(if $(RUN_DIR),--run-dir "$(RUN_DIR)") $(if $(RUN_ID),--run-id "$(RUN_ID)") \
		--log-mlflow $(EVALUATION_CSV_ARGS) $(EVALUATION_VARIANT_ARGS)

evaluate-local:
	@test -n "$(RUN_DIR)" || { echo 'Use: make evaluate-local RUN_DIR=runs/pilot-JOBID' >&2; exit 2; }
	$(PYTHON_CMD) "$(PROJECT_ROOT)/scripts/evaluation/evaluate_metrics.py" $(WORKFLOW_CONFIG_ARG) \
		--run-dir "$(RUN_DIR)" $(EVALUATION_CSV_ARGS) $(EVALUATION_VARIANT_ARGS)

original-accuracy:
	@test -n "$(RUN_DIR)" || { echo 'Use: make original-accuracy RUN_DIR=runs/pilot-JOBID' >&2; exit 2; }
	$(TRACKING_PYTHON_CMD) "$(PROJECT_ROOT)/scripts/evaluation/evaluate_original_accuracy.py" $(WORKFLOW_CONFIG_ARG) \
		--run-dir "$(RUN_DIR)" $(EVALUATION_CSV_ARGS) --log-mlflow

original-accuracy-local:
	@test -n "$(RUN_DIR)" || { echo 'Use: make original-accuracy-local RUN_DIR=runs/pilot-JOBID' >&2; exit 2; }
	$(PYTHON_CMD) "$(PROJECT_ROOT)/scripts/evaluation/evaluate_original_accuracy.py" $(WORKFLOW_CONFIG_ARG) \
		--run-dir "$(RUN_DIR)" $(EVALUATION_CSV_ARGS)

# ---------------------------------------------------------------------------
# Review
# ---------------------------------------------------------------------------
review-server:
	@./tools/potato-review/start.sh

merge-question:
	$(RUN_CMD) scripts/data/merging_orig_n_variant_csv.py	

# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
mlflow:
	bash "$(PROJECT_ROOT)/scripts/mlflow/start_mlflow.sh" $(WORKFLOW_CONFIG_ARG)

mlflow-tunnel:
	$(PYTHON_CMD) -m nlp_project.workflow_commands mlflow-tunnel $(WORKFLOW_CONFIG_ARG)

mlflow-check:
	$(TRACKING_PYTHON_CMD) "$(PROJECT_ROOT)/scripts/mlflow/check_mlflow.py" $(WORKFLOW_CONFIG_ARG)

# ---------------------------------------------------------------------------
# Documentation
# ---------------------------------------------------------------------------
doc:
	$(RUN_CMD) zensical serve

export_req:
	@command -v uv >/dev/null || (printf '%s\n' 'uv is required to export requirements files.'; exit 1)
	uv export --locked --no-default-groups --no-emit-project --format requirements-txt -o requirements.txt
	uv export --locked --no-default-groups --group dev --no-emit-project --format requirements-txt -o requirements-dev.txt
	uv export --locked --no-default-groups --group docs --no-emit-project --format requirements-txt -o requirements-docs.txt
	@printf '%s\n' 'Exported requirements.txt, requirements-dev.txt, requirements-docs.txt'

# ---------------------------------------------------------------------------
# Development
# ---------------------------------------------------------------------------
lint:
	$(RUN_CMD) ruff check .

format:
	$(RUN_CMD) ruff format .

test:
	$(RUN_CMD) pytest

test-mlflow-integration:
	UV_PROJECT_ENVIRONMENT=.venv-mlflow-test uv run --locked --group tracking-server \
		pytest --run-mlflow-integration tests/integration/test_mlflow.py -v

test-infrastructure:
	$(RUN_CMD) pytest --run-infrastructure -s

# ---------------------------------------------------------------------------
# Infrastructure
# ---------------------------------------------------------------------------
doctor:
	bash "$(PROJECT_ROOT)/scripts/dev/doctor.sh"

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