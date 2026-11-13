# CDS NLP II

Map VQA robustness experiments with Qwen2.5-VL-7B-Instruct and InternVL3-8B.
The pipeline validates prepared datasets, runs pinned adapters with greedy
inference, saves local JSONL/metadata, and optionally mirrors results to MLflow.
Pilot tooling prepares representative and long-answer cases and reports saved
measurements. Answer scoring and statistical analysis are separate stages.

**Validation status:** local fake/mocked tests and real-MLflow integration tests
are available. Successful real-GPU inference, final output-length calibration,
and measured runtime still require server validation. The checked-in output
limit is provisional.

## Local quick start

Use Python 3.12 and uv, from the repository root:

```bash
uv sync --locked
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked zensical build
```

Ordinary tests skip server integration tests and need no model weights or GPU.
The inference group is optional and is not installed by default. User datasets
and annotations must be prepared separately; installation does not create them.
See [local installation and tests](docs/setup/local-setup.md).

With prepared files available, validate an execution plan without loading models:

```bash
uv run --locked python -m nlp_project \
  --mode pilot --dry-run --config configs/models.toml \
  --questions-csv data/processed/original_questions.csv \
  --variants-csv data/processed/question_variants.csv \
  --image-dir data/raw/images --models qwen internvl \
  --output-dir runs/local-preflight
```

No arguments selects the original data-loading workflow. Inference is explicitly
selected using smoke, pilot or main mode. Existing output directories are rejected.

## Central workflow configuration

Run `make config-init`, adjust `config.toml`, then run `make config-check`.
The personal `config.toml` is Git-ignored. All settings are optional; the example
documents their defaults. Paths are resolved relative to the configuration file,
and `~` expands to your home directory. Environment variables are not interpolated.
Omitting `paths.review_csv`, `paths.images`, `paths.runs`, or `mlflow.artifacts` derives them from
`paths.scratch`. Tracking URLs default to the configured server host and port;
set separate client/tunnel and Slurm endpoints when needed.

The shared loader `nlp_project.workflow_config.load_workflow_config` validates
all five sections without creating directories, contacting services, or loading
models. It does not require Scratch access. Model parameters remain in
`configs/models.toml`, referenced by `experiment.models_config`.

Conversion, experiments, and evaluation use the same settings. Workflow Make
targets accept `CONFIG=/path/to/config.toml` (default: the checkout's `config.toml`).
Explicit CLI arguments override existing environment/make variables, which
override TOML. `--config` continues to select model parameters;
`--workflow-config` or the `CONFIG` environment variable selects workflow settings.
Without either, direct Python commands retain their legacy defaults. Slurm
wrappers and the server launcher also use the checkout's personal config when
present. See [configuration, override priorities and preflight checks](docs/setup/workflow-configuration.md).

```bash
make convert-data CONFIG=config.toml
make config-check CHECK=experiment
make sbatch-experiment
make evaluate-local RUN_DIR=/path/to/completed-run
```

Each new CLI/pipeline run saves its CSVs, model TOML, effective configuration,
and SHA-256 manifest before model loading. Evaluation uses these frozen inputs;
later changes to the original data/config files do not affect it. Legacy runs
without snapshots require explicit `QUESTIONS_CSV=... VARIANTS_CSV=...` on Make
evaluation targets. Evaluation needs no images or GPU models.
The MLflow server uses configurable database, artifact,
and log paths. `make mlflow-tunnel` opens the configured SSH forwarding;
`make mlflow-check` verifies the client endpoint and artifact access.
`make sbatch-experiment` runs inference, then local evaluation (unless
`[evaluation] enabled = false`), then publication of results and reports to
MLflow. Inspect `workflow.json` for independent inference/evaluation/upload
statuses. A failed stage makes the job exit nonzero even when inference succeeded.
Use `make resume-workflow RUN_DIR=/path/to/run` to retry evaluation/publication
without loading models or repeating inference.

## Documentation

```bash
make doc
```

Open the address printed by Zensical. Each component has an overview page and
subpages in its own directory, following the data loader structure:

| Section | Start here |
| --- | --- |
| Setup and validation | [Installation, tests, and server acceptance](docs/setup/00-setup.md) |
| Research requirements | [Map VQA requirements](docs/requirements/map-vqa-anforderungen.md) |
| Data loader | [CSV fields, IDs, links, and image paths](docs/components/data-loader/00-data-loader.md) |
| Models | [Configuration, interface, and adapters](docs/components/models/00-models.md) |
| Pipeline and results | [CLI, output format, and calibration pilot](docs/components/pipeline/00-pipeline.md) |
| MLflow | [Local server, SSH, tracking, recovery, and integration tests](docs/components/mlflow/00-mlflow.md) |

## Server execution

After preparing your checkout and data, submit from the server repository root:

```bash
sbatch scripts/smoke_qwen.sh /path/to/map.png "Which location is north of the station?"
sbatch scripts/smoke_internvl.sh /path/to/map.png "Which location is north of the station?"
```

These commands load real models and may download weights. Use a question that
matches the supplied map. Follow the [server validation procedure](docs/setup/server-validation.md)
for exact pilot preparation, execution, reporting, and acceptance checks.

## Optional tracking

For the server-hosted setup, start MLflow on Palladium:

```bash
make mlflow
```

On your laptop, open the UI tunnel and leave it running after authentication:

```bash
make mlflow-tunnel
```

Set `ssh.server`/`ssh.user` and `mlflow.tracking_uri = "http://127.0.0.1:5050"`
in the laptop's config first. Open <http://127.0.0.1:5050>; keep the tunnel
terminal open. From another laptop terminal, run `make mlflow-check` to verify
the HTTP/artifact round trip. Then, from a second server terminal:

```bash
sbatch scripts/check_mlflow.sh --tracking-uri http://127.0.0.1:5000
```

Follow the [three-step Palladium guide](docs/components/mlflow/palladium-quickstart.md)
for logs, UI checks and subsequent experiments. Tracking records and artifact
copies persist in the configured database and artifact paths on Palladium;
original result files also remain on the server.
If connectivity is lost, [upload them later](docs/components/mlflow/recovery.md).

To test this integration locally with a temporary MLflow server and fake adapters:

```bash
make test-mlflow-integration
```

No models or GPUs are used. [Legacy container commands](docs/setup/legacy-containers.md)
are separate from this direct-server workflow.

## Repository structure

```text
configs/                  Pinned model configuration
scripts/                  Smoke checks, Slurm jobs, pilot and connectivity tools
src/nlp_project/          Data loading, adapters, pipeline, tracking and reporting
tests/                    Local fake/mocked tests and opt-in server integrations
docs/setup/               Installation and server validation
docs/components/          Component overviews and reference guides
zensical.toml             Documentation navigation
pyproject.toml, uv.lock    Dependency groups and locked packages
```

See [contribution conventions](docs/CONTRIBUTION.md). Keep research inputs,
generated environments, run outputs and server storage separate from source code.
