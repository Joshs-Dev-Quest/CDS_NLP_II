# CDS NLP II

NLP experiments with Hugging Face Transformers, MLflow and PostgreSQL.
Training and evaluation are not implemented yet. The app currently prints a
readiness message.

## Documentation
The documentation is presented with the tool [Zensical](https://zensical.org/).  
To build these locally, an additional Python tool must be installed. 

The documentation can then be built locally and displayed in the browser.

```shell
make setup
make doc
```

Open the documentation pages on the website printed in the terminal output

## Setup Environment
Install dependencies and create `.venv` for developement:  
```bash
make setup
```

Uses `uv` if available and `pip` as fallback.

## Setup Application Container

To run the project, you need **Make** and **Docker with Compose**
(for example, Docker Desktop). The app and database run inside Docker.

1. Start Docker Desktop and open a terminal in this repository.
2. Create your local settings:

   ```bash
   make env-setup
   ```

3. Open `.env` and replace `POSTGRES_PASSWORD` with your own local password.
   If you have already started the database, keep its existing password.
   `make env-setup` does not overwrite an existing `.env`.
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
make test               # Run pytest; skip Docker integration tests
make test-integration   # Run the full integration test; Docker must be running
```

Currently, the only test is the integration test, so `make test` reports one
skipped test. `make test-integration` checks MLflow logging, artifact downloads
and data persistence using separate test resources, then removes those resources.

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
