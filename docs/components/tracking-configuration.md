# Optional tracking configuration and client

Install the remote client explicitly:

```sh
uv sync --locked --group tracking
```

The `tracking` group pins `mlflow-skinny==3.17.0`, matching the local server's
`mlflow==3.17.0`. It provides the remote client without installing MLflow's
server or SQL storage dependencies. The group is independent of `inference` and
is not installed by default.

## CLI configuration

| Option | Default | Purpose |
| --- | --- | --- |
| `--tracking` | Disabled | Explicitly request tracking |
| `--tracking-uri` | `MLFLOW_TRACKING_URI` when enabled | HTTP(S) server endpoint; the flag takes precedence |
| `--experiment-name` | `map-vqa-robustness` | Experiment grouping |
| `--run-name` | Unset | Optional descriptive run name |
| `--tracking-timeout` | `5` | HTTP connect/read timeout in seconds, from 1 to 300 |

An environment variable alone never enables tracking. Disabled runs ignore the
environment's URI, so an unrelated MLflow environment does not affect ordinary
inference or data loading. Explicit settings are validated even when disabled.
Names must contain non-whitespace text. Enabled tracking requires an HTTP(S)
endpoint with a valid hostname and port; filesystem and SQLite URIs are not
remote server addresses. URL queries and fragments are rejected.

For example, validate a tracking plan using prepared inputs:

```sh
MLFLOW_TRACKING_URI=http://127.0.0.1:5050 \
uv run --locked python -m nlp_project \
  --mode pilot --dry-run --tracking \
  --experiment-name map-vqa-robustness --run-name pilot-001
```

Use the usual input path flags if the prepared inputs are elsewhere. The JSON
plan includes the resolved `tracking` settings. Dry-run validates settings
locally without importing MLflow, checking reachability, constructing model
adapters, or creating results. It does not require the `tracking` dependency
group. Tracking flags are unavailable in `load` mode.

## Python client

`TrackingConfig` is an immutable validated configuration.
`resolve_tracking_config(...)` applies the environment fallback.
`create_tracking_client(config)` returns `None` when disabled, without importing
MLflow. When enabled, it lazily imports `MlflowClient` and passes the URI
explicitly, without changing MLflow's global tracking URI. A missing optional
client produces installation instructions.

The factory creates no experiments or runs and uploads no data itself. The
runner uses its native client through `ExperimentTracker`, which creates the
parent/model runs, logs configuration and measurements, and uploads copies of
the final files. Pass `tracking=TrackingConfig(...)` to `run_experiment(...)` or
`run_inference(...)` for Python execution. Ordinary inference with tracking
disabled continues to use local results. See [runner tracking](model-runner.md#optional-mlflow-tracking)
for lifecycle states, artifacts, and failure handling.
Use [saved-result uploads](tracking-recovery.md) to retry disconnected runs
without model inference.

Configuration, optional imports, client construction, and CLI preflight are
tested with mocks and fake adapters. No tests require model weights, a GPU,
network access, or a running MLflow server.

See the [local server guide](../mlflow-server.md) for hosting and
[MLflow's client package documentation](https://github.com/mlflow/mlflow/blob/master/libs/skinny/README_SKINNY.md)
for the lightweight client.
