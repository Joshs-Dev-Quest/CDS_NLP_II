# Central workflow configuration

Initialize once, then edit the personal file:

```bash
make config-init
make config-check
```

`config-init` copies `configs/workflow.example.toml` and refuses to overwrite an existing
file. `configs/workflow.toml` is Git-ignored. An alternative file is selected consistently
with `CONFIG=/path/to/settings.toml` on workflow Make targets, or with
`--workflow-config /path/to/settings.toml` on Python entry points. `--config`
on the inference CLI still selects the separate model TOML.
The personal file is required by Make workflow targets; a missing explicitly
selected file is an error, never silently replaced with defaults.

The shared loader validates keys and types without starting services, importing
model adapters, contacting MLflow, or creating directories. All keys are
optional; see `configs/workflow.example.toml` for defaults. Changes in a TOML file apply
when the command/job reads it; this step does not yet freeze configuration at
Slurm submission time.

## Priority and paths

Settings resolve in this order:

1. Explicit CLI flags such as `--questions-csv`, `--tracking-uri`, `--mode`, or `--config`.
2. Non-empty supported environment variables, including values passed as `make NAME=value`.
3. The selected TOML file, with built-in defaults for omitted fields.

Make command-line variable assignments override inherited environment values
according to Make's normal rules. No `.env` file is sourced by the Python
workflow commands. The existing Docker Compose setup continues using `.env`.

| Existing variable | Setting / use |
| --- | --- |
| `CONFIG` | Workflow config file; explicit `--workflow-config` wins |
| `REVIEW_CSV` | `paths.review_csv`, conversion review export |
| `REVIEW_ORIGINALS_CSV` | `paths.originals_csv`, conversion source metadata |
| `REVIEW_VARIANTS_CSV` | `paths.variants_csv`, conversion source metadata |
| `REVIEW_IMAGE_DIR` | `paths.images`, conversion/inference images |
| `REVIEW_OUTPUT_DIR` | `paths.prepared_data`, conversion output and inference CSV directory |
| `EXPERIMENT_MODE` | `experiment.mode`, inference mode |
| `EXPERIMENT_NAME` | `mlflow.experiment`, new inference experiment |
| `EXPERIMENT_TRACKING_URI` | Tracking URL; takes precedence over `MLFLOW_TRACKING_URI` |
| `MLFLOW_TRACKING_URI` | Tracking URL when no explicit flag or `EXPERIMENT_TRACKING_URI` is set |
| `MLFLOW_PORT` | `mlflow.port`, server listener only; use a tracking URL override to change client endpoints |

Relative **TOML paths** (including `experiment.models_config`) are resolved
against the configuration file's directory. `paths.review_csv`, `paths.images`,
`paths.runs`, and `mlflow.artifacts` derive from `paths.scratch` when omitted.
Other explicit relative paths are relative to the config directory, not Scratch.
Relative **CLI and environment paths** are resolved against the caller's working
directory. `~` is expanded; `${...}` substitutions inside TOML are not supported.

Recovery with `--upload-results` preserves the experiment name saved in the run's
metadata. `mlflow.experiment` and `EXPERIMENT_NAME` apply to new inference, not
recovery. An explicit `--experiment-name` can select an experiment before MLflow
run IDs have been assigned; changing the experiment of an existing MLflow run
remains an error. Tracking URL overrides still apply to recovery.

Inference expects `original_questions.csv` and
`question_variants.csv` inside `paths.prepared_data`. Conversion reads the
separate source metadata CSVs from `paths.originals_csv` and `paths.variants_csv`.
At run start these files and the model TOML are captured and saved in the run.
Evaluation uses this snapshot instead of current config/environment data paths.
For legacy runs without a snapshot, pass the original CSVs explicitly:

```bash
make evaluate RUN_DIR=/path/to/legacy-run \
  QUESTIONS_CSV=/path/to/original_questions.csv \
  VARIANTS_CSV=/path/to/question_variants.csv
```

The `original-accuracy` targets need only `QUESTIONS_CSV`. Direct Python commands
use `--questions-csv`/`--variants-csv`. A declared but incomplete or corrupted
snapshot is an error; there is no implicit fallback to current prepared data.

## Run commands

```bash
make convert-data CONFIG=/path/to/settings.toml
make sbatch-experiment CONFIG=/path/to/settings.toml EXPERIMENT_MODE=smoke
make resume-workflow RUN_DIR=/path/to/completed-run CONFIG=/path/to/settings.toml
make evaluate RUN_DIR=/path/to/completed-run CONFIG=/path/to/settings.toml
make evaluate RUN_ID=mlflow-run-id CONFIG=/path/to/settings.toml
make evaluate-local RUN_DIR=/path/to/completed-run CONFIG=/path/to/settings.toml
```

The `original-accuracy` and `original-accuracy-local` targets accept the same
`CONFIG` and `RUN_DIR` variables. Local evaluation never contacts MLflow.
Logged evaluation uses `mlflow.tracking_uri`, usually the local SSH-tunnel
endpoint. Batch experiments and `scripts/check_mlflow.sh` use
`mlflow.job_tracking_uri`; it must be reachable from the allocated compute node.
Evaluation does not need images or Scratch access. For `RUN_DIR`, the saved
directory must be accessible; for `RUN_ID`, only the local evaluation cache and
MLflow endpoint are needed. Legacy runs also need explicitly supplied CSVs.

Batch experiments automatically run `inference → local evaluate_metrics →
publication` in the same Slurm job. `[evaluation] enabled = true` is the default;
`false` skips scoring and still publishes inference results. Model adapters are
closed before evaluation begins. The parent MLflow run is finalized only after
publication of the reports and workflow status. `workflow.json` records the
independent `inference`, `evaluation`, and `upload` states; successful inference
alone does not make the job successful.

`make resume-workflow` retries the CPU evaluation and publication using saved
snapshots. It preserves run IDs and the evaluation switch saved at run start,
even if the current TOML changes. Its connection uses the current client URI;
an explicit destination also permits publishing a previously local-only run.
Direct `python -m nlp_project --upload-results RUN_DIR` recognizes `workflow.json`
and resumes the whole managed workflow as well. No model, image, original CSV,
or GPU is required. Concurrent resumes of the same directory are rejected.

Direct Python commands remain supported, with or without a workflow file:

```bash
uv run --locked python -m nlp_project --workflow-config configs/workflow.toml --dry-run
uv run --locked python scripts/import_reviewed.py --workflow-config configs/workflow.toml
uv run --locked python scripts/evaluate_metrics.py --workflow-config configs/workflow.toml \
  --run-dir /path/to/completed-run --log-mlflow
```

With a workflow file, inference defaults to `experiment.mode`, models come from
`experiment.models_config`, and outputs are placed below `paths.runs`. Tracking
still requires `--tracking` for direct inference; batch experiments enable it.
New interactive run names include a timestamp and random suffix. Batch names
default to `<mode>-<Slurm-job-id>` and follow the effective mode, including
explicit `--mode` overrides. Explicit `--run-name` and `--output-dir` win.

Without a workflow file (flag or `CONFIG`), direct `python -m nlp_project`
retains load mode, `data/processed/` CSVs, `data/raw/images`, and
`configs/models.toml`. Existing fully specified conversion/evaluation CLI calls
also remain supported. Slurm wrappers and the MLflow server launcher use the
checkout's personal config when present; otherwise they use their shared Python
defaults. Direct `sbatch scripts/...` submission is still from the repository
root. For another working directory, use Make, which passes the absolute config
and project root into the Slurm job while preserving the caller's directory:

```bash
make -f /path/to/checkout/Makefile config-check CONFIG=./settings.toml
make -f /path/to/checkout/Makefile sbatch-experiment CONFIG=./settings.toml
```

`make mlflow CONFIG=...` reads `mlflow.host`, `mlflow.port` (or `MLFLOW_PORT`),
`mlflow.database`, `mlflow.artifacts`, and `mlflow.log_file`. The database path
is independent of Scratch and must use storage suitable for SQLite locking.
Logs are appended and also displayed in the terminal. See [server storage](../components/mlflow/local-server.md).

`make mlflow-tunnel CONFIG=...` uses `ssh.server`, optional `ssh.user`,
`ssh.local_port`, and `ssh.remote_host` (default `127.0.0.1`), forwarding to the
remote `mlflow.port`. It binds only to laptop loopback and exits if forwarding
cannot be established. `ssh.remote_host` is resolved on the SSH server.
Set the laptop's `mlflow.tracking_uri` to `http://127.0.0.1:<ssh.local_port>`.
`make mlflow-check CONFIG=...` uses this client URI for the existing dummy
metric and artifact round trip; `scripts/check_mlflow.sh` uses the job URI.
Server, tunnel, and client checks do not require any dataset or model files.
The server needs write access to its three storage paths; the tunnel needs none.

Direct inference CLI calls keep their inference-only behavior; the automatic
workflow is selected by the Slurm wrapper. Library callers can request it with
`run_experiment(..., postprocess=True)`. `make evaluate RUN_ID=...` downloads
the run's inputs into `paths.evaluation_cache` and publishes only evaluation
results to the existing runs; it never replays inference uploads or resumes the
original workflow. `RUN_DIR=...` keeps the existing local-directory behavior.
The legacy Docker and Potato commands continue using their own configurations.

## Operation-specific checks

```bash
make config-check                              # schema only, no path requirements
make config-check CHECK=convert                 # export, metadata, images, writable output
make config-check CHECK=experiment              # prepared CSVs, model TOML, images, writable run root
make config-check CHECK=evaluation RUN_DIR=...  # snapshot integrity, saved results, writable local run
make config-check CHECK=server                 # writable database, artifacts and server log
```

Checks inspect permissions without creating directories. Evaluation checks
neither Scratch nor image files. It validates the saved model TOML checksum as
part of snapshot integrity, without importing models or requiring original
model configuration files. Legacy evaluation checks require the same explicit
`QUESTIONS_CSV`/`VARIANTS_CSV` overrides as evaluation commands. These are local preflight checks;
they do not establish MLflow connectivity or GPU compatibility. Use the existing
Slurm connectivity check for the actual network route from a compute node.


## Hypothesis tests

`[evaluation.statistics]` supports `enabled = true` and `seed = 42` by default.
Bootstrap and permutation each use 10,000 resamples; permutation uses `seed + 1`.
New runs save these settings in their checksummed configuration. Automatic
postprocessing and `resume-workflow` retain the saved settings. Old runs without
these fields use the defaults.

Manual evaluation uses explicit `--statistics` / `--no-statistics` and
`--statistics-seed` flags first, then the selected workflow config (including
its defaults), then saved settings if no config/flag was selected.
There are no additional environment variables. Disabling only statistics keeps
all other metrics; `evaluation.enabled` controls automatic evaluation as a whole.
Changed statistical settings create a new evaluation report identity. See
[hypothesis tests and MLflow fields](../components/evaluation/statistics.md).

The default personal file now lives at `configs/workflow.toml`. Existing root
files remain usable via `CONFIG=config.toml`. When migrating, adjust relative
paths for the new directory; see the repository’s `configs/README.md`.
