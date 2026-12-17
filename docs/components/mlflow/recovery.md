# Connection failures and uploading saved results

The runner always writes local results on the machine executing inference.
Tracking errors are recorded under `tracking.errors` in `metadata.json` and
reported as warnings. They do not count as model errors or change a successful
inference run into a failed one. After the first remote failure, further remote
calls stop for that execution. Restore the connection to the central server and upload
the saved directory later. For managed batch workflows, inference status stays
independent, but evaluation/publication failure makes the overall job fail.

## Resume a batch workflow

```bash
make resume-workflow RUN_DIR=/path/to/saved-run CONFIG=/path/to/config.toml
```

The default Slurm workflow evaluates after inference and publishes afterward.
Its `workflow.json` records independent inference, evaluation and upload states.
Recovery runs CPU evaluation from saved snapshots and retries all requested
publication. It never opens original input paths, images, model weights, or a
GPU, and it reuses existing MLflow run IDs. The evaluation switch saved at run
start is retained. Partially failed/interrupted inference cannot become a fully
successful workflow merely because postprocessing succeeds.

The CLI below also recognizes `workflow.json`: `--upload-results` resumes the
managed workflow, while directories without it keep the legacy raw-upload
behavior. `--dry-run` only validates saved files/settings and does not score or
publish. `.workflow.lock` rejects concurrent postprocessing of one run.
Postprocessing errors preserve results and snapshot files. Error details live in
`workflow.json`; model/early tracking errors remain in `metadata.json`.
Managed runs are also identified by their checksummed configuration. A missing
or invalid `workflow.json` is rejected rather than silently falling back to a
raw upload that could finish a previously failed workflow.

## Choose the failed step

| Saved state | Action | Expected outcome |
| --- | --- | --- |
| Inference complete; evaluation error | Fix the reported evaluation cause and run `make resume-workflow RUN_DIR=...` | Score the saved predictions, then publish; no inference |
| Inference complete; upload error/offline server | Restart/reconnect MLflow, verify the endpoint, then use `resume-workflow` | Retry publication using the same IDs; local results remain intact |
| Inference partial or interrupted | Inspect model errors in `metadata.json` and Slurm logs; resume only to publish what was saved | Overall workflow remains failed/interrupted; missing predictions are not generated |
| Evaluation disabled | No recovery needed if the other stages completed | Optional `make evaluate RUN_ID=...` adds reports without rewriting the original workflow status |
| Published run needs new metrics | `make evaluate RUN_ID=...` from the reader's machine | Report-only publication, no base upload or new base runs |
| Missing/corrupted frozen inputs or unfinished metadata | Restore an intact complete run directory or diagnose the interrupted writer | Validation fails instead of substituting today's source files |

`workflow.json` on the inference machine is the source for postprocessing
errors when MLflow is unreachable; the remote status may still reflect an
older attempt. Check the command's exit code and local state, not just the UI.
Retry serially from one complete run directory. Preserve all input snapshots,
hidden receipts and state files when copying it.

## Network limits

The default HTTP connect/read timeout is **5 seconds**, with **zero automatic
HTTP retries**. Set a different timeout with `--tracking-timeout SECONDS`
(an integer from 1 to 300). These settings apply to client construction,
tracking API calls, and proxied artifact uploads. They override MLflow's
inherited timeout/retry settings only during synchronous tracking operations;
previous environment values are restored afterward. Multipart proxy uploads
are disabled so artifact requests follow the same policy.

These are socket connect/read timeouts, not a hard wall-clock limit for the
whole upload: a successful upload has multiple requests, and a read timeout
measures inactivity. DNS resolution and a peer that keeps sending data can
take longer. The policy avoids long retry/backoff loops when a laptop sleeps
or a tunnel disconnects. Larger files or slow connections may need a longer
timeout. See [MLflow environment variables](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.environment_variables.html).

## Upload a saved directory

Only the optional client is needed. Run this on the server where the files were
saved, or on a computer holding a copy of the complete directory:

```sh
uv run --locked --group tracking python -m nlp_project \
  --upload-results runs/pilot-001 \
  --workflow-config /path/to/config.toml \
  --tracking-timeout 10
```

The configured client URI must be reachable from the machine running the upload.
Priority is explicit `--tracking-uri`, then non-empty `EXPERIMENT_TRACKING_URI`,
then `MLFLOW_TRACKING_URI`, then `mlflow.tracking_uri` in the selected workflow
config. Without these overrides, recovery uses the URI saved in the manifest.
Experiment and run names default to the saved values. An experiment name cannot change after
run IDs have been saved; a changed URI must still lead to the same MLflow data
if IDs already exist. Missing or mismatched IDs are reported instead of being
replaced with a new hierarchy on another server.

You can also upload an experiment originally executed with tracking disabled:
provide its destination URI and, optionally, `--experiment-name` and `--run-name`.
The upload uses stored configuration and measurements, without importing model
adapters, opening images, loading datasets, or rerunning inference. Reference
answers, models, and the original input paths are not needed.

Validate the directory and settings without importing MLflow, contacting the
server, or writing files:

```sh
uv run --locked python -m nlp_project \
  --upload-results runs/pilot-001 \
  --workflow-config /path/to/config.toml --dry-run
```

The directory must contain schema-version-2 `metadata.json`,
`configuration.json`, and `results.jsonl`. Configuration values and result
counts are checked before contacting MLflow. Finalized successful, failed, and
handled-interruption results can be uploaded. A `running` manifest is rejected
to avoid uploading an active experiment or claiming an unfinalized run is
complete. Uploads do not resume model inference.

## Retrying safely

Saved parent and child IDs are reused and verified against remote execution
identity/provenance. Missing IDs are searched by a persistent execution UUID and
model role before creating runs. The UUID is saved before remote creation, so
the next attempt can recover a run whose creation response was lost.
Directories from the preceding schema-version-2 implementation can reuse their
known IDs using input fingerprint and local run-ID checks.

After an acknowledged final artifact upload, a local `.mlflow-upload.json`
receipt records a checksum of all uploaded files, including the new runs' source
CSVs, model TOML and input manifest. Snapshot format and hashes are checked even
when a receipt exists. Legacy runs without snapshots retain the original
three-file receipt behavior. Repeating the command
with unchanged files and destination returns `already_uploaded` without
creating a client or making remote calls for raw inference uploads. This receipt
does not acknowledge evaluation or workflow publication: managed recovery still
retries those stages. Missing receipts or partial uploads
are retried using the same run IDs. Metrics are resent at the original saved
finish timestamp and step zero; terminal times use the original finish time.
For a managed workflow, model-child times retain inference timing; the parent
is finalized at workflow publication time.

Uploads retain `results.jsonl`, `configuration.json` and any input snapshot
byte-for-byte. Original source paths are not opened during recovery. Only
tracking fields in `metadata.json`, the receipt, and `.upload.lock` are updated
by raw uploads. Managed recovery additionally updates evaluation outputs,
`workflow.json`, and `.workflow.lock`.
The original configuration snapshot still describes how inference ran, even
when tracking was enabled only afterward. Previous tracking errors remain in
the manifest after recovery; a successful retry changes tracking status to
`complete` while preserving the inference outcome.

An advisory file lock rejects simultaneous uploads from the same directory.
Keep the lock file; its presence alone does not mean an upload is active.
Avoid uploading separate copies of the same experiment concurrently: those
copies cannot share this local lock. Deleted remote runs are not automatically
recreated. Recovery relies on the destination retaining its MLflow database.

For the direct upload CLI, exit codes are **0** for uploaded, already uploaded,
or validated; **1** for a remote tracking failure; **2** for invalid
input/configuration. Managed recovery returns nonzero while the overall workflow
is failed/interrupted, even if this upload attempt succeeded. GNU Make reports
a failed recipe with its own nonzero exit status. Direct inference remains
independent of tracking failures.

## Verification

`tests/test_upload.py` uses fake adapters and an in-memory mocked client. It
covers saved-ID reuse, lost creation responses, partial uploads, missing
receipts, repeated successful uploads, old manifests, mismatched destinations,
local file preservation, locking, CLI exit codes, dry-run, and timeout policy
restoration. It loads no model weights and starts no server.
