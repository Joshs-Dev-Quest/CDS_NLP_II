# CDS NLP II

NLP experiments with Hugging Face Transformers, MLflow and PostgreSQL.
The main pipeline currently loads and validates prepared data. Model inference
and evaluation are not implemented yet.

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
4. Start the services and, once the [prepared data](#data-loading) is available,
   run the pipeline:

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

## Data loading

The main entry point calls `run_pipeline`, which currently runs only the data
loader and returns the loaded dataset. The CLI prints the number of original
questions and variants. Missing or invalid input produces an error and exit
code 1; no example data is created automatically.

The default input paths are:

- `data/processed/original_questions.csv`
- `data/processed/question_variants.csv`
- `data/raw/images/`

`make run` uses these defaults. Docker mounts the local `data/` directory at
`/app/data` read-only. A variants CSV containing only its header is sufficient
when variants are not available yet.

You can also run the pipeline locally with uv, using the defaults or explicit
paths:

```bash
uv run --locked nlp-project
uv run --locked nlp-project --questions-csv data/processed/original_questions.csv --variants-csv data/processed/question_variants.csv --image-dir data/raw/images
```

`python -m nlp_project` supports the same arguments. `--help` and `--version`
work without any prepared data. Relative paths are resolved from the working
directory.

`nlp_project.data.loader.load_dataset` loads prepared question and variant CSV
files, validates their fields and links, and checks image paths against a local
image directory. See the [loading guide](docs/data/csv-loading.md#loading-a-prepared-dataset)
for the input format, usage and returned data. Data preparation is separate;
the loader does not generate annotations or run models.

## Tests

Testing also requires [uv](https://docs.astral.sh/uv/getting-started/installation/).
It installs the required Python version and test dependencies when needed.

```bash
make test               # Run pytest; skip Docker integration tests
make test-integration   # Run the full integration test; Docker must be running
```

`make test` runs schema, CSV conversion, grouping, image-path, complete-loader
and pipeline/CLI tests using a small excerpt of real MapVerse records and
temporary files, and skips Docker integration tests.
Image-path resolution is described in
[the loading guide](docs/data/csv-loading.md#image-paths). The fixture provenance
and test-only metadata are described in
[tests/fixtures/README.md](tests/fixtures/README.md).
`make test-integration` also checks MLflow logging, artifact downloads and data
persistence using separate test resources, then removes those resources.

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
