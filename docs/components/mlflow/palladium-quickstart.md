# Hosting and experiments

Use the Palladium account with write access to the source data, run directory
and MLflow storage. Run commands from the checkout with Python 3.12 and uv.
People who only need results follow [View results](server-execution.md).

## Configure once

```bash
make config-init
```

Edit `configs/workflow.toml`. Set the data paths, `experiment.models_config`,
`mlflow.database`, `mlflow.artifacts`, and `mlflow.log_file`. Choose a database
filesystem suitable for SQLite locking; Scratch is not assumed to provide it.
Artifacts and original runs can remain on Scratch. Relative paths resolve from
the config file. Keep `[evaluation] enabled = true` for automatic scoring.

Configure the two endpoints according to the actual cluster route:

| Setting | Purpose |
| --- | --- |
| `mlflow.host`, `mlflow.port` | Listener on the hosting machine; loopback is the default |
| `mlflow.tracking_uri` | Endpoint used by checks and recovery on this machine |
| `mlflow.job_tracking_uri` | Endpoint reachable from the allocated Slurm node |

`127.0.0.1` works only when the caller reaches the server on the same machine
(or through an established tunnel). If compute and hosting nodes differ,
configure a cluster-supported route and the corresponding listener. Do not
assume a successful login-node or browser check proves compute-node access.
See [storage and endpoints](local-server.md) for details.

## Start and check

```bash
make config-check CHECK=server
make mlflow
```

Wait for `Application startup complete`. The command installs the locked server
dependencies in `.venv-mlflow`; no model weights are loaded. Output is displayed
and appended to `mlflow.log_file`. Use `tmux` or a cluster-approved persistent
session so MLflow survives SSH disconnects.

From another server terminal, submit the existing connection test:

```bash
sbatch scripts/check_mlflow.sh --workflow-config "$PWD/configs/workflow.toml"
```

For another config, pass its absolute path. Read
`slurm-check-mlflow-<job-id>.out` and `.err`. Success prints
`Connectivity exit code: 0`; its JSON records hostname, job ID, tracking URI
and Run ID. The `map-vqa-connectivity` experiment contains a FINISHED run with
`connectivity_ok=1` and `connectivity.txt`. This checks metric and artifact
upload/download from the allocated node. The check requests A100 placement like
the experiment but performs no GPU computation or model loading.

## Submit experiments

With the reviewed export and source data available:

```bash
make convert-data
make config-check CHECK=experiment
make sbatch-experiment
```

All Make workflow commands accept `CONFIG=/absolute/path/to/config.toml`.
`config-check` checks input paths and permissions without loading models.
Actual submission loads real models and may download weights. Complete the
[GPU calibration and runtime checks](../../setup/server-validation.md) before
main-mode execution; the provisional output limit still blocks main mode.

The job runs **inference → local evaluation → publication to MLflow**. It stores
results and frozen evaluation inputs below `paths.runs`, and logs the output
path and Run IDs. Inspect `slurm-map-vqa-<job-id>.out` and `.err`.
`workflow.json` records independent inference, evaluation and upload states.
The parent run is FINISHED only when the requested workflow succeeds; model
children retain their inference outcomes. `[evaluation] enabled = false` skips
scoring but still publishes inference results.

## Recover and operate

For failed evaluation or upload, after fixing the cause:

```bash
make resume-workflow RUN_DIR=/path/to/saved-run CONFIG=/path/to/config.toml
```

This uses the saved snapshots and run IDs without inference. Original CSVs,
images, weights and a GPU are unnecessary. Partial or interrupted inference
stays partial/interrupted: postprocessing cannot fill missing predictions.
See the [recovery guide](recovery.md) for the state table and legacy uploads.

Stop with Ctrl+C in the server terminal and restart using the same config and
storage. The laptop tunnel can be closed independently; running jobs only need
the server and job endpoint. Follow [restart, backup and restore](local-server.md#restart-backup-and-restore)
for maintenance and [Palladium acceptance](palladium-validation.md) to verify
the Slurm route and access by a second account.
