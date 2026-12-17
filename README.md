# CDS NLP II

Map VQA robustness experiments with Qwen2.5-VL-7B-Instruct and InternVL3-8B.
The shared workflow is **inference → local evaluation → publication to MLflow**.
One account hosts MLflow and runs experiments; other people view and evaluate
results through MLflow without access to Scratch.

## 1. Hosting and experiments

**Start here: [MLflow Setup — step-by-step commands](docs/components/mlflow/palladium-quickstart.md).**

On Palladium, use the account with write access to the data and run directories.
Python 3.12 and uv are required. From the checkout:

```bash
make config-init
# Edit configs/workflow.toml: paths, database, artifacts and reachable tracking endpoints.
make config-check CHECK=server
make mlflow
```

Keep the server running in a persistent session. In another server terminal:

```bash
sbatch scripts/check_mlflow.sh --workflow-config "$PWD/configs/workflow.toml"
# Wait for "Connectivity exit code: 0" in the Slurm log before submitting experiments.
make convert-data
make config-check CHECK=experiment
make sbatch-experiment
```

Conversion requires the reviewed export and source data. Configure
`mlflow.job_tracking_uri` for the compute nodes: their `localhost` may be a
different machine from the MLflow host. Keep `mlflow.database` on storage
suitable for SQLite locking, separately from the Scratch artifact directory.
The server serves artifacts over HTTP.

Evaluation, including the paired hypothesis tests, runs automatically unless
`[evaluation] enabled = false`. `[evaluation.statistics]` controls the statistical
tests (`enabled = true`, `seed = 42` by default).
Each run saves the actual CSVs, model configuration and checksums. A later
source change therefore does not change its evaluation inputs. Independent
inference, evaluation and upload states are saved in `workflow.json`; failures
produce a nonzero job exit. Retry saved evaluation/publication without inference:

```bash
make resume-workflow RUN_DIR=/path/to/saved-run
```

See [hosting and experiments](docs/components/mlflow/palladium-quickstart.md),
[restart and backup](docs/components/mlflow/local-server.md#restart-backup-and-restore),
and [recovery](docs/components/mlflow/recovery.md).

## 2. View results

A browser and an SSH connection to the host are sufficient to view results.
For the Make commands and optional reevaluation, use a local checkout with
Python 3.12 and uv. Scratch access, images, model weights and a GPU are unnecessary.

```bash
make config-init
# Edit the client settings below in configs/workflow.toml, then:
make mlflow-tunnel
```

```toml
[paths]
evaluation_cache = ".cache/evaluation"
[mlflow]
tracking_uri = "http://127.0.0.1:5050"
port = 5000
[ssh]
server = "palladium.fhgr.ch"
user = "your-own-account"
local_port = 5050
remote_host = "127.0.0.1"
```

Keep the tunnel open and visit <http://127.0.0.1:5050>. Select the configured
experiment (default `map-vqa`) and expand a parent run to compare model metrics.
Reports are under the parent run's `evaluation/metrics/` artifacts, including
`statistics.json` and `statistics.html`; model metrics use the `stats_` prefix.
To recalculate metrics, copy a parent or model Run ID from the UI:

```bash
make evaluate RUN_ID=<mlflow-run-id>
```

This downloads frozen inputs to the local cache and publishes evaluation
reports to the existing runs. It leaves inference artifacts, run IDs and the
original workflow status unchanged. Publishing requires write access through
the MLflow API, not write access to Scratch. `RUN_DIR=/path/to/run` remains
available for local directories; `make evaluate-local RUN_DIR=...` stays offline.
See [viewing and reevaluation](docs/components/mlflow/server-execution.md).

Both workflows accept `CONFIG=/path/to/config.toml`. The personal `configs/workflow.toml`
is Git-ignored; relative paths are relative to that file and `~` is expanded.
Explicit CLI flags override supported environment/Make variables, which override
TOML. `--config` still selects model parameters; `--workflow-config` selects the
workflow file. See the [configuration reference](docs/setup/workflow-configuration.md).

## Development and verification

```bash
uv sync --locked
make test
make lint
uv run --locked ruff format --check .
uv run --locked zensical build
make test-mlflow-integration
```

Ordinary tests use fakes and mocks. The opt-in integration suite starts temporary
MLflow servers and uses fake models; it checks publication, recovery, restart,
and repeatable evaluation with an inaccessible client Scratch path.
It does not establish cluster routing or permissions of a real second account.
See [integration coverage](docs/components/mlflow/integration-tests.md) and the
[Palladium acceptance record](docs/components/mlflow/palladium-validation.md).
Real GPU compatibility, runtime measurements and final output-length calibration
also remain separate [server validation](docs/setup/server-validation.md) tasks.

Run `make doc` to browse the full documentation. Start with
[setup](docs/setup/README.md), [pipeline](docs/components/pipeline/README.md),
[evaluation](docs/components/evaluation/README.md), or [MLflow](docs/components/mlflow/README.md).
[Legacy containers](docs/setup/legacy-containers.md) and
[contribution conventions](docs/CONTRIBUTION.md) are documented separately.
