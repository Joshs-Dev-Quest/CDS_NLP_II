# MLflow Setup

Run commands on Palladium from the repository directory, except for the laptop
connection in step 7. Requires Python 3.12, `uv`, `tmux`, Slurm access and writable
server storage. Replace example paths and job IDs with your own values.

## 1. Open the project and create the config

```bash
cd /path/to/CDS_NLP_II
uv sync --locked
make config-init
nano configs/workflow.toml
```

Run `config-init` only once. It refuses to overwrite an existing file.

## 2. Set paths and endpoints

Edit the existing entries in `configs/workflow.toml`; do not add duplicate tables:

```toml
[paths]
scratch = "/ABSOLUTE/PATH/TO/NLP-MapVerse"
originals_csv = "../data/original_questions.csv"
variants_csv = "../data/variant_questions.csv"
prepared_data = "../data/processed/prepared-test"

[mlflow]
database = "/SQLITE-COMPATIBLE/PATH/mlflow.db"
log_file = "../.mlflow/server.log"
experiment = "map-vqa"
host = "127.0.0.1"
port = 5000
tracking_uri = "http://127.0.0.1:5000"
job_tracking_uri = "http://127.0.0.1:5000"

[experiment]
mode = "pilot"
models_config = "models.toml"

[evaluation]
enabled = true

[evaluation.statistics]
enabled = true
seed = 42
```

Unless overridden, these locations are relative to `scratch`:

| Content | Path |
| --- | --- |
| Review export | `transfer/resolved_questions.csv` |
| Map images | `data/imgs/` |
| Saved runs | `runs/` |
| MLflow artifacts | `mlflow/artifacts/` |

Keep the database on storage suitable for SQLite locking; do not assume Scratch
supports it. Relative config paths resolve from `configs/`, so `../data/` refers
to the checkout's data directory.

**If Slurm runs on another machine:** set `job_tracking_uri` to a reachable server
address, such as `http://MLFLOW-HOST:5000`, and bind `host` to the corresponding
cluster-approved interface. `127.0.0.1` always refers to the calling machine.
Complete the Slurm connection check in step 4 before submitting experiments.

```bash
make config-check
make config-check CHECK=server
```

## 3. Start MLflow in a persistent session

```bash
tmux new -s mlflow
make mlflow
```

Wait for `Application startup complete`. Press **Ctrl+B, then D** to detach;
MLflow keeps running. Output is also appended to `mlflow.log_file`.
The launcher installs its server dependencies automatically.

## 4. Check access from a Slurm node

Back in the regular shell, from the repository directory:

```bash
sbatch scripts/check_mlflow.sh --workflow-config "$PWD/configs/workflow.toml"
```

Insert the returned job ID:

```bash
JOB_ID=12345
squeue -j "$JOB_ID"
cat "slurm-check-mlflow-${JOB_ID}.out"
cat "slurm-check-mlflow-${JOB_ID}.err"
```

After completion, require **`Connectivity exit code: 0`**. The check verifies
metrics and artifact upload/download. It loads no models but requests GPU-node
placement. On failure, inspect the server log and endpoints. Browser access
alone does not prove that a compute node can reach MLflow.

## 5. Prepare the data

The review export, original/variant metadata CSVs and images must exist at the
configured paths.

```bash
make config-check CHECK=convert
make convert-data
make config-check CHECK=experiment
```

If the prepared CSVs already exist, skip the first two commands. Conversion
refuses to overwrite an existing output directory; select a new
`paths.prepared_data` directory for a new export. All export rows are retained
by default, so check the review state before converting.

## 6. Submit an experiment and check the result

```bash
make sbatch-experiment
```

Insert the new job ID:

```bash
JOB_ID=12346
squeue -j "$JOB_ID"
tail -n 80 "slurm-map-vqa-${JOB_ID}.out"
tail -n 80 "slurm-map-vqa-${JOB_ID}.err"
```

The job loads real models and runs **inference → evaluation, including hypothesis
tests → MLflow publication**. The logs contain the output directory and Run IDs.
Check the saved workflow status:

```bash
RUN_DIR=/ABSOLUTE/PATH/TO/RUN
cat "$RUN_DIR/workflow.json"
```

Success means overall status `complete` and `Experiment exit code: 0` in the
Slurm log. Unsuitable statistical inputs receive an explicit `not_applicable`
status. Use `main` only after [GPU validation and calibration](../../setup/server-validation.md);
the provisional output limit still blocks main mode.

## 7. Open the results

**On your laptop**, using its own client config and SSH connection:

```bash
make mlflow-tunnel
```

Set `ssh.server`, optionally `ssh.user`, and `ssh.remote_host` to reach the
MLflow listener from the SSH host. Set `mlflow.port = 5000`,
`mlflow.tracking_uri = "http://127.0.0.1:5050"` and `ssh.local_port = 5050`.
Keep the tunnel open and visit <http://127.0.0.1:5050>.

Select `map-vqa`. Model runs contain metrics, including `stats_*`; the parent
run contains `statistics.json` and `statistics.html` under `evaluation/metrics/`.
Share the host, port, experiment name and Run ID for access through MLflow.
See [View results](server-execution.md) for browsing and reevaluation.

## Recovery and restart

**Retry evaluation or publication** after fixing the cause:

```bash
make resume-workflow RUN_DIR=/ABSOLUTE/PATH/TO/RUN
```

This reuses saved data and settings without inference. It does not generate
missing predictions from a failed inference run.

**Restart the server:**

```bash
tmux attach -t mlflow
# Stop the running server with Ctrl+C and wait for shutdown, then:
make mlflow
```

Keep the same config, database and artifact storage. Detach with **Ctrl+B, D**.
For backups, stop MLflow and copy the database and artifacts together; see
[backup and restore](local-server.md#restart-backup-and-restore).

All Make commands also accept `CONFIG=/path/to/workflow.toml`.
Actual Palladium acceptance remains pending.
