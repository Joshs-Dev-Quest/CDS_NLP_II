# CDS NLP II

NLP experiments with Hugging Face Transformers, MLflow and PostgreSQL.
Training and evaluation are not implemented yet. The app currently prints a
readiness message.

## Setup

To run the project, you need **Make** and **Docker with Compose**
(for example, Docker Desktop). The app and database run inside Docker.

1. Start Docker Desktop and open a terminal in this repository.
2. Create your local settings:

   ```bash
   make setup
   ```

3. Open `.env` and replace `POSTGRES_PASSWORD` with your own local password.
   If you have already started the database, keep its existing password.
   `make setup` does not overwrite an existing `.env`.
4. Start the services and run the app:

   ```bash
   make up
   make run
   ```

Open MLflow at **http://localhost:5000**. If port 5000 is busy, set
`MLFLOW_PORT=5050` in `.env`, run `make up` again and use **http://localhost:5050**.

## Everyday commands

```bash
make          # Show all commands
make status   # Check running services
make logs     # Follow MLflow logs; Ctrl+C closes the log view
make down     # Stop and remove containers, keeping stored data
```

Database data, MLflow artifacts and downloaded models are kept in Docker volumes.
They survive `make down`. Deleting the volumes removes their contents.

## Tests

Testing also requires [uv](https://docs.astral.sh/uv/getting-started/installation/).
It installs the required Python version and test dependencies when needed.

```bash
make test                  # Run pytest; skip Docker integration tests
make test-integration      # Check MLflow integration; Docker must be running
make test-infrastructure   # Also check Docker ports and data persistence
```

Currently, the only test is the integration test, so `make test` reports one
skipped test. `make test-integration` checks the app's connection to MLflow and
the logging and retrieval of parameters, metrics and artifacts. It runs in CI.

`make test-infrastructure` additionally checks that PostgreSQL has no published
host port and MLflow is only exposed on loopback. It also removes and recreates
the containers, keeping their volumes, and verifies that the logged data survives.
Run it when changing the Docker setup; these additional checks do not run in
regular CI.

Both commands use separate test resources and remove them after the test.

## Repository structure

```text
CDS_NLP_II/
├── Makefile             # Setup, Docker and test commands
├── compose.yaml         # App, MLflow and PostgreSQL services
├── .env.example         # Template for local settings
├── pyproject.toml       # Python package and dependencies
├── uv.lock              # Locked dependency versions
├── configs/             # Planned model and experiment settings
├── data/                # Planned raw, processed and evaluation data
├── experiments/         # Planned experiment definitions
├── infra/docker/        # Dockerfiles and MLflow dependencies
├── notebooks/           # Planned exploratory notebooks
├── scripts/             # Standalone integration test runner
├── src/nlp_project/     # Application code
└── tests/integration/   # MLflow checks and pytest integration test
```

Empty planned directories may be missing after cloning. Your local `.env` and
Python environment are not tracked by Git.
