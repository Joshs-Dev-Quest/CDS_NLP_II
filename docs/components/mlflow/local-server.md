# Local MLflow server

The same startup command works in a server checkout. For the server-hosted
setup and laptop UI forwarding, follow [Palladium quick start](palladium-quickstart.md).
The instructions below describe starting it on your own computer; storage
always belongs to the machine where `make mlflow` runs.

Start MLflow directly on your computer from the repository root:

```bash
make mlflow
```

The Make target runs `scripts/start_mlflow.sh`, which installs the locked
`tracking-server` dependency group with uv and
starts MLflow at <http://127.0.0.1:5000>. Python 3.12 and uv are required.
It uses a separate `.venv-mlflow` environment so server dependencies do not
replace your development environment.
This group does not install the inference dependencies or load model weights.
Stop the server with **Ctrl+C**. Run the same command to start it again.

If port 5000 is occupied:

```bash
make mlflow MLFLOW_PORT=5050
```

Open <http://127.0.0.1:5050> in that case. The script resolves storage relative to
the repository, regardless of the directory from which it was launched.

## Persistent storage

All server data is stored in the Git-ignored `.mlflow/` directory:

| Path | Contents |
| --- | --- |
| `.mlflow/mlflow.db` | SQLite database containing experiments, runs, parameters, metrics, and tags |
| `.mlflow/artifacts/` | Uploaded files, such as result JSONL files and reports |

SQLite is a local database file, not a separate database service. It requires
no PostgreSQL installation or database account. Both the database and artifacts
survive stopping and restarting MLflow. To back them up, stop the server and copy
the whole `.mlflow/` directory together.

## Artifact uploads and remote experiments

The server explicitly enables `--serve-artifacts` and creates experiments with
the `mlflow-artifacts:/` artifact root. Clients upload and download artifacts
over HTTP; only the MLflow server accesses `.mlflow/artifacts/` on your computer.
The GPU server therefore needs no shared filesystem or database service.

MLflow listens on your computer's loopback interface. Remote experiments will
need a connection such as an SSH tunnel to reach it. Your computer and MLflow
must remain running for uploads. Enable the runner's optional client with
`--tracking` and supply the reachable endpoint using `--tracking-uri` or
`MLFLOW_TRACKING_URI`. Starting this server alone does not enable tracking.
See [tracking configuration](configuration.md) and
[runner tracking](../pipeline/results.md#optional-mlflow-tracking).

When creating experiments, let the server choose their artifact location.
Existing experiments retain the artifact location recorded when they were
created; restarting the server does not convert an old filesystem artifact URI
into a proxied URI.

See the [MLflow tracking server documentation](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/)
for SQLite storage and proxied artifact access.
