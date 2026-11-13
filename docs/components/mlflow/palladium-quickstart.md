# Connect to MLflow on Palladium

This is the server-hosted setup: MLflow and its data stay on Palladium. Your
laptop uses an SSH tunnel to view the UI. Run server commands from the
repository root, `~/Projekte/nlp/CDS_NLP_II`.

## 1. Start MLflow on the server

In a terminal connected to **Palladium**:

```bash
make config-init  # once per checkout, then adjust config.toml
make mlflow
```

Wait for `Uvicorn running on http://127.0.0.1:5000` and
`Application startup complete`. Keep this process running. The
`StarletteDeprecationWarning` shown during startup is nonfatal when application
startup completes successfully.

Set `mlflow.database`, `mlflow.artifacts`, and `mlflow.log_file` in the server's
config before starting. The database path is independent of Scratch; choose
storage suitable for SQLite locking. Artifacts can live on Scratch. Output is
shown in the terminal and appended to the configured log file. No separate
database service is needed. To keep the process alive
after closing its SSH session, run it in a persistent session such as `tmux`.

## 2. Open the tunnel on your laptop

In a separate terminal **on your laptop**:

```bash
make config-init  # once in the laptop checkout
# Edit config.toml as shown below, then:
make mlflow-tunnel
```

The laptop config uses the same format but its own paths and endpoints:

```toml
[mlflow]
port = 5000 # actual MLflow port on Palladium
tracking_uri = "http://127.0.0.1:5050"
[ssh]
server = "palladium.fhgr.ch"
user = "your-username" # omit to use ~/.ssh/config or the default username
local_port = 5050
remote_host = "127.0.0.1" # resolved from Palladium
```

The command forwards `127.0.0.1:5050` to `127.0.0.1:5000` from the SSH server.
Use `CONFIG=...` on both `mlflow-tunnel` and `mlflow-check` for an alternative
config. The laptop needs no Scratch access or permission on server storage.

Enter your SSH password or key passphrase if requested. After successful
authentication, **no shell prompt or further output is expected**: `-N` keeps
the tunnel open without starting a remote shell. Leave this terminal running.

Open **<http://127.0.0.1:5050>** in your laptop's browser.

| Address | Used by |
| --- | --- |
| Laptop `127.0.0.1:5050` | Your browser, forwarded through SSH |
| Palladium `127.0.0.1:5000` | MLflow and experiments running on Palladium |

The ports can differ. If laptop port 5050 is occupied, change `ssh.local_port`
and `mlflow.tracking_uri` together; keep `mlflow.port` at the server's actual port.
If the page does not load, check that MLflow is still running and inspect SSH
errors. Silence after authentication is normal; an explicit error is not.
SSH uses `ExitOnForwardFailure=yes`, so a local port conflict returns an error
instead of leaving an unusable forwarding session open.

From another laptop terminal, run `make mlflow-check`. It uses the configured
client endpoint and verifies a dummy metric and an artifact upload/download
round trip. This writes a small diagnostic run through the server API.

## 3. Submit the connectivity test on the server

Open another terminal connected to **Palladium**, leaving MLflow and the tunnel
running. From the repository root:

```bash
sbatch scripts/check_mlflow.sh --tracking-uri http://127.0.0.1:5000
```

Set the central config's `mlflow.job_tracking_uri` to the endpoint reachable from compute nodes,
or use the explicit URI above. Slurm prints `Submitted batch job ...`; the test runs when
resources become available.

Read the logs using that job ID. For example, if it printed `12345`:

```bash
cat slurm-check-mlflow-12345.out
cat slurm-check-mlflow-12345.err
```

Success prints `Connectivity exit code: 0`. The check records its execution
hostname/job ID, logs a dummy metric, and uploads/downloads a small artifact.
It loads no models and uses no GPU computation, although its allocation
requests GPU-node placement to match experiment jobs.

In your laptop's MLflow UI, select **`map-vqa-connectivity`** and check the run:

- Status: **FINISHED**
- Metric: **`connectivity_ok = 1`**
- Artifact: **`connectivity.txt`**

This confirms that the allocated node could reach MLflow and store results.
A successful browser connection alone checks the tunnel, not Slurm-job access.
If Slurm uses another machine, its `localhost` refers to that machine; use a
cluster-supported route to Palladium rather than assuming this URI works there.

## After the check

For subsequent experiment jobs on Palladium, keep using its port 5000:

```bash
sbatch scripts/run_experiment.sh --tracking-uri http://127.0.0.1:5000
```

This submits real model inference, unlike the connectivity test. Supply your
prepared inputs/configuration as described in [server validation](../../setup/server-validation.md).
For saved-result recovery, use the same server-side endpoint with
`--upload-results`; see [recovery uploads](recovery.md).

Closing the laptop tunnel disconnects your UI. Server-side experiments can
continue tracking while MLflow remains running and reachable on Palladium.
Ctrl+C stops the tunnel in its laptop terminal, or MLflow in its server terminal.
Keep both for continued browsing; keep MLflow running for continued tracking.

The [alternative laptop-hosted setup](server-execution.md) uses `ssh -R` and
port 15000. It is a different hosting arrangement from the steps above.
