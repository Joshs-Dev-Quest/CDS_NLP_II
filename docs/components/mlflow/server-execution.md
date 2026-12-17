# View results

Use your own SSH account to reach the central MLflow service. Neither browsing
nor reevaluation needs Scratch access, original datasets, images, model weights
or a GPU. The server account reads and writes its artifact storage on your behalf.
Hosting and experiment submission are described in the
[other operating guide](palladium-quickstart.md).

## Connect once

For Make commands, use a local checkout with Python 3.12 and uv:

```bash
make config-init
```

Edit the following sections in `configs/workflow.toml` (do not add duplicate TOML tables):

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

Use your SSH alias instead of the hostname if configured; omit `ssh.user` to
use the SSH config's user. `remote_host` is resolved from the SSH server and
must reach the MLflow listener. Ask the hosting person for the actual endpoint.
Only `paths.evaluation_cache` needs to be writable locally for reevaluation;
server database, artifact and Scratch paths are not opened by this workflow.

```bash
make config-check
make mlflow-tunnel
```

Authenticate and leave the tunnel open. Silence after authentication is normal.
The command exits on forwarding failure. If port 5050 is occupied, change both
`ssh.local_port` and `mlflow.tracking_uri`, keeping `mlflow.port` equal to the
actual server port. Every command accepts `CONFIG=/path/to/client.toml`.

## Browse and compare

Open <http://127.0.0.1:5050> in a browser. Select the experiment (default
`map-vqa`, or the name supplied by the hosting person), then a parent run.
Expand its model children and compare metrics such as `exact_match`,
`paraphrase_invariance_rate` and their sample counts.

On the parent, inspect `workflow_status`, `inference_status`,
`evaluation_status` and `upload_status`. FINISHED means the requested workflow
completed, not that answers were correct. Inspect `workflow.json` for errors
and whether scoring was disabled. A child can have successful inference while
the parent failed during evaluation or publication.

Parent artifacts include `results.jsonl`, `configuration.json`, `metadata.json`,
`inputs/` snapshots and `evaluation/metrics/<evaluation-id>/` reports:
`metrics.json`, `answers.jsonl`, `groups.jsonl`, plus `statistics.json` and
`statistics.html` for the paired hypothesis tests. Statistical metrics use the
`stats_` prefix; `metrics_statistics_status` explains disabled or unavailable tests. Download them through the UI.
See [metric definitions and limitations](../evaluation/metrics.md) when interpreting
scores. Copy the **Run ID**, not the experiment ID, for optional reevaluation.

## Optional reevaluation

In another local terminal:

```bash
make evaluate RUN_ID=<parent-or-model-run-id>
```

The command downloads the published inputs into `paths.evaluation_cache`,
validates their checksums, computes metrics locally, then publishes evaluation
metrics and reports to the existing parent/model runs. A model Run ID selects
its parent and all models in that run. Repeating the command reuses the cache
for the same server URI and parent Run ID. It does not upload inference
artifacts, create new base runs, or change the original workflow's terminal status.
A failure returns a nonzero exit; fix the connection or cause and repeat it.

Publication requires permission to write via MLflow's API. Lack of Scratch
write access is compatible with that permission; a read-only MLflow account
can browse but cannot publish reports. The SSH tunnel does not itself create
MLflow roles. `make mlflow-check` is an optional connection test that **writes**
a diagnostic run and checks metric/artifact upload and download.

For an accessible local copy, keep using `make evaluate RUN_DIR=/path/to/run`.
For offline scoring, use `make evaluate-local RUN_DIR=/path/to/run`.
These operate on the local directory; Run-ID reevaluation is the separate
report-only path. Older runs without frozen CSVs require explicitly supplied
references: `QUESTIONS_CSV=/path/to/originals.csv VARIANTS_CSV=/path/to/variants.csv`.
No automatic fallback to the current dataset is made.

Closing the tunnel ends your connection but does not stop the server or jobs.
If a run is incomplete because publication failed, ask the hosting person to
[resume its saved workflow](recovery.md); reevaluation does not repair a missing
base upload. The [second-account acceptance check](palladium-validation.md)
records whether this path works with the actual cluster permissions.
