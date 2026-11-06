# CDS NLP II

NLP experiments with Hugging Face Transformers, MLflow and PostgreSQL.
The main pipeline currently loads and validates prepared data. Qwen and InternVL
inference can be selected with `--mode smoke`, `--mode pilot`, or `--mode main`.
Use `--dry-run` to validate an inference plan without loading models.
See the [pipeline and CLI guide](docs/components/pipeline-cli.md) for model
selection, paths, main-dataset checks, and result directories.

Use the [calibration and runtime pilot](docs/components/pilot.md) to prepare
representative inputs and long lists/rankings locally, then summarize later
GPU measurements without rerunning inference.

Model configuration and optional inference dependencies are prepared locally.
See the [model configuration guide](docs/components/model-configuration.md)
for pinned revisions, provisional settings, and validation still needed on the
GPU server.

The [shared model interface](docs/components/model-interface.md) converts loaded
data into traceable inference inputs and defines the common prompt and adapter
contract. Its tests use local data and fake adapters only.

The [Qwen adapter guide](docs/components/qwen-adapter.md) and
[InternVL adapter guide](docs/components/internvl-adapter.md) document loading,
generation, and explicit GPU smoke commands. Ordinary tests and PR CI use
mocked models and preprocessing, without loading weights.

See the [GPU server guide](docs/gpu-server.md) for submitting the Slurm smoke
jobs, checking their logs, and managing the Hugging Face model cache.

The [inference runner guide](docs/components/model-runner.md) describes paired
adapter execution, JSONL results, run metadata, and local fake-adapter tests.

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

## Local MLflow server

```bash
make mlflow
```

Open <http://127.0.0.1:5000>. SQLite records and uploaded artifacts persist in
the Git-ignored `.mlflow/` directory. No separate database service is required.
See the [local MLflow server guide](docs/components/mlflow/local-server.md) for details.

Optional remote client settings and CLI preflight are described in the
[tracking configuration guide](docs/components/mlflow/configuration.md).
Tracking defaults to disabled. Enabled runs mirror server-local results to
MLflow using a parent experiment run and one child run per selected model.
If the connection is lost, [upload the saved run later](docs/components/mlflow/recovery.md)
with `--upload-results`; model inference is not repeated.

Run `make test-mlflow-integration` to verify the complete tracking integration
with a temporary local MLflow server and fake adapters. Ordinary tests skip
these server tests. See the [integration test guide](docs/components/mlflow/integration-tests.md).

See [MLflow server execution](docs/components/mlflow/server-execution.md) for
SSH tunnelling, `sbatch scripts/check_mlflow.sh`,
`sbatch scripts/run_experiment.sh`, and interpreting runs in the UI.

## Optional Application Container

To use the container setup, you need **Make** and **Docker with Compose**
(for example, Docker Desktop). The app and database run inside Docker.

1. Start Docker Desktop and open a terminal in this repository.
2. Create your local settings:

   ```bash
   make env-setup
   ```

3. Open `.env` and replace `POSTGRES_PASSWORD` with your own local password.
   If you have already started the database, keep its existing password.
   `make env-setup` does not overwrite an existing `.env`.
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

The Python entry point in `src/nlp_project/__main__.py` calls `run_pipeline`,
which by default runs the data loader and returns the loaded dataset.
The script prints the number of original questions and variants. Missing or
invalid input raises an error; no example data is created automatically.

The default input paths are:

- `data/processed/original_questions.csv`
- `data/processed/question_variants.csv`
- `data/raw/images/`

`make run` uses these defaults. Docker mounts the local `data/` directory at
`/app/data` read-only. A variants CSV containing only its header is sufficient
when variants are not available yet.

You can also run the pipeline locally with uv:

```bash
uv run --locked python -m nlp_project
```

On the GPU server, a batch/job script can start `python -m nlp_project` in the
project's Python environment. Run it from the project directory: the paths in
`__main__.py` are relative to the working directory. For other paths, use `--questions-csv`, `--variants-csv`, and `--image-dir`,
or call `run_pipeline` with explicit paths from Python.

`nlp_project.data.loader.load_dataset` loads prepared question and variant CSV
files, validates their fields and links, and checks image paths against a local
image directory. See the [loading guide](docs/data/csv-loading.md#loading-a-prepared-dataset)
for the input format, usage and returned data. Data preparation is separate;
the loader does not generate annotations or run models.

## Tests

Install the test dependencies with `make setup`. Docker must be running for
the integration tests.

```bash
make test                  # Run pytest; skip Docker integration tests
make test-integration      # Check MLflow integration; Docker must be running
make test-infrastructure   # Also check Docker ports and data persistence
```

`make test` runs schema, CSV conversion, grouping, image-path, complete-loader
and pipeline tests using a small excerpt of real MapVerse records and
temporary files, and skips Docker integration tests.
Image-path resolution is described in
[the loading guide](docs/data/csv-loading.md#image-paths). The fixture provenance
and test-only metadata are described in
[tests/fixtures/README.md](tests/fixtures/README.md).
`make test-integration` also checks the app's connection to MLflow and the
logging and retrieval of parameters, metrics and artifacts. It runs in CI.

`make test-infrastructure` additionally checks that PostgreSQL has no published
host port and MLflow is only exposed on loopback. It also removes and recreates
the containers, keeping their volumes, and verifies that the logged data survives.
Run it when changing the Docker setup; these additional checks do not run in
regular CI.

Both integration commands use separate test resources and remove them after the test.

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
