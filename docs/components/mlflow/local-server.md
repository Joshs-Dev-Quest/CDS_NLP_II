# MLflow server and persistent storage

Use the same command on your computer or the central server. Paths belong to
the machine running MLflow; clients use HTTP and need no filesystem access to
the database or artifacts. See [hosting and experiments](palladium-quickstart.md)
and [viewing results](server-execution.md) for the two operating workflows.

```bash
make config-init  # once, then edit configs/workflow.toml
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

## Restart, backup and restore

Server output appears in the terminal and is appended to `mlflow.log_file`.
Stop with **Ctrl+C**, then run the same Make command to restart. SIGTERM also
stops the MLflow worker processes. To keep the service alive after disconnecting
SSH, run it in `tmux` or a cluster-approved persistent session.

### Restart

1. Finish or pause new experiment/recovery submissions before maintenance.
   An active job can retain local results and fail publication while MLflow is down.
2. Stop MLflow with Ctrl+C in its persistent session (or SIGTERM to its launcher),
   and wait for shutdown. Keep the database, artifacts and saved run directories.
3. Run `make mlflow CONFIG=/absolute/path/to/the-same-config.toml` again.
4. After startup, run `make mlflow-check CONFIG=...` from a connected client.
   Confirm a known Run ID, its metrics and a downloaded artifact still exist.
   The check itself creates a new diagnostic run, not an experiment result.
5. Resume any interrupted publication with `make resume-workflow RUN_DIR=... CONFIG=...`.

A restart does not require `config-init`, a new experiment or a new database.
Existing clients can reconnect to the same endpoint. Changing a URL for a tunnel
is fine only if it still reaches the database holding their saved Run IDs.

### Consistent backup

While MLflow is **fully stopped**, copy these items into a dated backup directory
on separate persistent storage. Keep all parts from the same maintenance window:

| Item | Why it is needed |
| --- | --- |
| `mlflow.database` and any adjacent SQLite `-wal`, `-shm`, `-journal` files if present | Experiment metadata, run IDs, parameters and metrics |
| Entire `mlflow.artifacts` directory | Published inputs, predictions, evaluation reports and workflow status |
| Complete run directories under `paths.runs` | Local snapshots, results, workflow state and receipts, including not-yet-uploaded runs |
| Personal workflow config, model config and Git revision | Restore paths, endpoints and the application version |
| `mlflow.log_file` and relevant Slurm logs | Operational evidence; archive separately if desired |

Use a copy/archive tool that includes hidden files and preserves directory
structure and ownership/permissions. Do not copy only the SQLite file while the
server is accepting writes, or back up only Scratch: neither is a complete,
consistent service backup. Do not delete the original until the backup has been
verified. Record the backup location and the configured absolute storage paths.

### Restore

Stop the target server first. Restore the database and artifacts from the **same
backup** to the recorded locations, with permissions for the hosting account.
Use empty destination directories; retain the old storage separately until the
restored copy has been checked. Restore complete local run directories if
pending publication must be recovered. Start with the saved application version
and config, check a known Run ID and download/compare a known artifact, then
run the connection check and resume pending workflows as needed.

Proxied artifacts can be moved by copying their full contents and updating
`mlflow.artifacts` while stopped. Merely changing a path does not migrate files.
Existing experiments with filesystem artifact URIs are not automatically
converted to proxied URIs and may still require their original paths. Preserve
the database: creating a blank database would lose the IDs used for recovery.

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
bash scripts/start_mlflow.sh --workflow-config configs/workflow.toml \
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
