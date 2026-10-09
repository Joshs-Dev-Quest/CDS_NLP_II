# CDS NLP II

A Python foundation for NLP experiments with Hugging Face Transformers, MLflow
and PostgreSQL. Training and evaluation pipelines are not implemented yet; the
application currently prints a readiness message.

## Quick start

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) with
Docker Compose. Run the following commands from the repository root.

1. Start Docker Desktop and create your local configuration if it does not exist:

   ```bash
   test -f .env || cp .env.example .env
   ```

   Set `POSTGRES_PASSWORD` in `.env` before the first database start. Keep an
   existing password if you already initialized the database. `.env` is ignored
   by Git and excluded from Docker builds.

2. Build and start PostgreSQL and MLflow:

   ```bash
   docker compose up -d --build --wait mlflow
   ```

   Open **http://localhost:5000**. If port 5000 is occupied, set `MLFLOW_PORT=5050`
   in `.env`, rerun the command, and open **http://localhost:5050**.

3. Run the application as a one-off job:

   ```bash
   docker compose run --rm --build app
   ```

   The app container is removed when it finishes. PostgreSQL and MLflow keep running.

Useful commands:

```bash
docker compose ps                 # Check service status
docker compose logs -f mlflow     # Follow server logs; Ctrl+C exits the log view
docker compose down              # Remove containers, keeping persistent volumes
```

## Local Python and tests

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). The project
uses Python 3.12; uv can install it if needed.

```bash
uv sync --locked
uv run --locked python -m nlp_project
uv run --locked pytest
uv run --locked pytest --run-integration -s
```

The default pytest command skips Docker integration tests. Currently, the suite
contains one integration test and no unit tests. With `--run-integration`, Docker
must be running: the test builds both images, logs and downloads a text artifact,
checks persistence after container recreation, and cleans up its isolated test
resources. It uses its own credentials and port, without requiring your `.env`.

The same checks can also run without pytest:

```bash
python3 scripts/test_integration.py
```

## Configuration and storage

| Variable in `.env` | Purpose |
| --- | --- |
| `POSTGRES_DB` | Database name; defaults to `mlflow` |
| `POSTGRES_USER` | Database user; defaults to `mlflow` |
| `POSTGRES_PASSWORD` | Required local database password |
| `MLFLOW_PORT` | Local MLflow port; defaults to `5000` |

The app receives `MLFLOW_TRACKING_URI=http://mlflow:5000` inside Compose.
For a Python client running on your Mac, use `http://localhost:5000` instead
(or your configured `MLFLOW_PORT`). PostgreSQL is accessible only within the
Compose network; MLflow is published only on the local loopback interface.

Named volumes store PostgreSQL data, MLflow artifacts and the Hugging Face
model cache. They survive container replacement and `docker compose down`.
**`docker compose down -v` deletes these volumes and their contents.** Database
credentials initialize an empty volume; editing `.env` does not change the
password of an existing database user. The model cache is populated when code
actually downloads models.

In the next update, the build is going to include a makefile that should make the
things easier.

## Repository structure

```text
CDS_NLP_II/
├── compose.yaml                  # PostgreSQL, MLflow and the on-demand app
├── .dockerignore                 # Excludes local data, secrets and caches from builds
├── .env.example                  # Template for local runtime configuration
├── .gitignore
├── .python-version               # Python 3.12
├── pyproject.toml                # Package, dependencies and pytest configuration
├── uv.lock                       # Locked Python dependencies
├── README.md
├── LICENSE
├── configs/                      # Planned configuration scaffold
│   ├── agents/
│   ├── evaluation/
│   ├── models/
│   └── retrieval/
├── data/                         # Planned local dataset scaffold
│   ├── raw/
│   ├── processed/
│   └── evaluation/
├── experiments/                  # Planned experiment scaffold
│   └── experiment_sets/
├── infra/
│   └── docker/
│       ├── Dockerfile            # Python application image
│       ├── mlflow.Dockerfile     # MLflow server image with PostgreSQL driver
│       ├── mlflow-requirements.in
│       └── mlflow-requirements.txt
├── notebooks/                    # Planned exploratory notebooks
├── scripts/
│   └── test_integration.py       # Standalone Compose integration test runner
├── src/
│   └── nlp_project/
│       ├── __init__.py
│       ├── __main__.py           # python -m nlp_project
│       ├── cli.py                # nlp-project command
│       ├── agents/               # Planned modules
│       ├── evaluation/
│       ├── extraction/
│       ├── ingestion/
│       ├── retrieval/
│       └── utils/
└── tests/
    ├── conftest.py               # Enables --run-integration
    └── integration/
        ├── mlflow_roundtrip.py   # MLflow client checks inside a test container
        └── test_compose.py       # pytest entry point
```

Empty scaffold directories are not tracked by Git and may be absent after a
fresh clone. Local `.env`, `.venv/` and generated caches are omitted from the tree.
