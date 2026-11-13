# MLflow server and persistent storage

Use the same command on your computer or the central server. Paths belong to
the machine running MLflow; clients use HTTP and need no filesystem access to
the database or artifacts. See [Palladium quick start](palladium-quickstart.md)
for the hosting and reviewer workflow.

```bash
make config-init  # once, then edit config.toml
make config-check CHECK=server
make mlflow
```

Python 3.12 and uv are required. The Make target runs `scripts/start_mlflow.sh`
and installs the locked `tracking-server` group in `.venv-mlflow`, separately
from your development environment. No inference dependencies or weights are
loaded. `CONFIG=/path/to/settings.toml` selects another file.

## Storage configuration

```toml
[mlflow]
database = "/path/to/sqlite-compatible-storage/mlflow.db"
artifacts = "/scratch/NLP-MapVerse/mlflow/artifacts"
log_file = "/path/to/logs/mlflow.log"
host = "127.0.0.1"
port = 5000
tracking_uri = "http://127.0.0.1:5000"
job_tracking_uri = "http://127.0.0.1:5000"
```

Choose actual paths for your server. The SQLite database is independent of
`paths.scratch`: its default is `.mlflow/mlflow.db` relative to the config file.
Keep it on a filesystem known to support SQLite locking; the launcher cannot
certify a cluster filesystem's suitability. Do not move it onto shared Scratch
just because artifacts are stored there. If the checkout itself is on shared
storage, set a suitable absolute database path separately.

Artifacts default to `<paths.scratch>/mlflow/artifacts`; for local-only use set
`artifacts = ".mlflow/artifacts"`. Logs default to `.mlflow/server.log`.
Relative paths resolve against the configuration file, not the launch directory.
The launcher checks permissions before starting MLflow and creates missing
directories only on actual server start. Errors identify the setting and path.
Only the hosting account needs write access to these server paths.

Server output appears in the terminal and is appended to `mlflow.log_file`.
Stop with **Ctrl+C**, then run the same Make command to restart. SIGTERM also
stops the MLflow worker processes. To keep the service alive after disconnecting
SSH, run it in `tmux` or a cluster-approved persistent session.

To back up, stop the server and copy the database and artifact directory
together; retain the config so their locations are recorded. Logs can be
archived separately. When moving an existing proxied artifact store, copy its
contents to the new destination while MLflow is stopped. Merely changing the
path does not migrate old files. Existing experiments with filesystem artifact
URIs are not automatically converted to proxied URIs.

## Endpoints and overrides

`mlflow.host` and `mlflow.port` select the listener. `mlflow.tracking_uri` is the
client endpoint, while `mlflow.job_tracking_uri` must be reachable from Slurm
compute nodes. A node's `localhost` refers to that node. Use a cluster-supported
route or tunnel when server and inference run on different machines.
The launcher allows localhost Host headers and the hostname configured in the
job endpoint. For direct compute-node access, configure both the appropriate
listener and job endpoint. Loopback remains the default for SSH forwarding.

`MLFLOW_PORT` (including `make mlflow MLFLOW_PORT=5050`) overrides the listener
port. Client, job, and tunnel destinations must match the actual server port;
changing the environment variable does not rewrite URLs stored in the config.
Direct launcher CLI flags override TOML and the port environment variable:

```bash
bash scripts/start_mlflow.sh --workflow-config config.toml \
  --port 5050 --database /path/to/state/mlflow.db \
  --artifacts /path/to/artifacts --log-file /path/to/logs/server.log
```

## Proxied artifact access

The server explicitly enables `--serve-artifacts`, uses the configured
`--artifacts-destination`, and creates experiments with `mlflow-artifacts:/`.
Uploads, downloads, and artifact listings go through MLflow HTTP endpoints.
Clients need neither a Scratch mount nor permission to open the database.
Let the server select new experiments' artifact locations.

`make mlflow-check CONFIG=...` runs the existing connectivity checker against
the client endpoint. On Slurm use `scripts/check_mlflow.sh`, which selects the
job endpoint. Both checks log a dummy metric and upload/download an artifact.
They therefore require permission to write through MLflow, even when the client
has no write permission on the server filesystem.
