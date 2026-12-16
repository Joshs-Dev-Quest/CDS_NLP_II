# Palladium acceptance record

The local integration suite verifies the application with temporary MLflow
servers and fake models. Actual Slurm routing and permissions of a second
account require the checks below on Palladium. These are acceptance instructions
for the operators, not a record that they have already passed.

## Current status

| Check | Status / evidence |
| --- | --- |
| Local HTTP integration: inference, evaluation, publication, recovery, Run-ID reevaluation | Covered by `tests/integration/test_mlflow.py`; run `make test-mlflow-integration` |
| Restart with the same storage, unchanged base artifacts/IDs and repeatable reader evaluation | Covered by `test_shared_workflow_survives_server_restart` with fake models |
| Connection from an actual Slurm compute node | **Open — not performed** |
| Second account without Scratch write access | **Open — not performed** |
| Restart/backup restore on Palladium storage | **Open — not performed** |

Local verification on 2026-11-13: **649 ordinary tests passed** (13 opt-in
integration cases skipped), and **12 MLflow integration tests passed** using
`.venv-mlflow-test/bin/python -m pytest --run-mlflow-integration tests/integration/test_mlflow.py`.
Ruff checks, formatting, the Zensical build and local link-target checks passed.

On 2026-11-13, an initial SSH attempt could not resolve `palladium.fhgr.ch`;
no remote command was executed. Further Palladium checks were explicitly
excluded by the repository owner. The procedure below is left for a separately
authorized operator. Local tests must not be reported as cluster acceptance.

## 1. Hosting account and compute node

Use the configured checkout and the real hosting config. Record the Git revision,
date, hosting user/hostname, storage paths and effective job endpoint. Preserve
any environment/Make overrides in the record; they take priority over TOML.

```bash
make config-check CHECK=server CONFIG=/absolute/path/to/host.toml
make mlflow CONFIG=/absolute/path/to/host.toml
```

From another terminal in the checkout, submit the existing checker with the
same config:

```bash
sbatch scripts/check_mlflow.sh --workflow-config /absolute/path/to/host.toml
```

Record the job ID, `slurm-check-mlflow-<job-id>.out` and `.err`, actual hostname,
tracking URI and returned Run ID. Require `Connectivity exit code: 0`, a
FINISHED diagnostic run in `map-vqa-connectivity`, `connectivity_ok=1`, and a
successful `connectivity.txt` upload/download comparison. A browser or
login-node check alone does not satisfy this test.

Use a completed workflow run with frozen inputs for the reader test below.
Record its parent and model IDs, terminal states, configuration parameters,
and SHA-256 hashes of all base artifacts: `metadata.json`, `configuration.json`,
`results.jsonl`, every `inputs/` file and `workflow.json`. A connectivity-only
run has no evaluation inputs and cannot be used for `make evaluate`.

## 2. Second account without Scratch write access

The second person uses their own account and credentials. Confirm its identity
and that it has no write permission on the **actual** configured artifact and
run directories (verify those paths exist with the hosting account first).
Record the existing ACL/permission evidence; do not change cluster permissions
for this check. A separate config file by itself is not a second-account test.

From that person's laptop or writable home directory, follow
[View results](server-execution.md). Use their SSH login, the central server's
actual port and a local writable `paths.evaluation_cache`:

```bash
make mlflow-tunnel CONFIG=/path/to/reader.toml
```

With the tunnel open, in another terminal:

```bash
make mlflow-check CONFIG=/path/to/reader.toml
make evaluate RUN_ID=<completed-parent-run-id> CONFIG=/path/to/reader.toml
make evaluate RUN_ID=<the-same-parent-run-id> CONFIG=/path/to/reader.toml
```

Require successful UI access, comparison of both model runs, artifact download,
and two successful evaluations with the same report contents in the local cache.
Require the uploaded reports under the existing parent's `evaluation/metrics/`
path and evaluation metrics on the existing children. Compare the recorded
base hashes and run IDs afterward: they must be unchanged, with no new base
runs and no changed inference/workflow terminal status. The diagnostic check
creates its own run in `map-vqa-connectivity`; exclude it from base-run counts.

Publishing requires API write permission even though the account cannot write
to Scratch. If the service separately restricts API writes, record that limitation
instead of claiming that UI browsing proves evaluation publication works.

## 3. Maintenance and recovery

At an agreed maintenance time, follow [restart and backup](local-server.md#restart-backup-and-restore).
After restarting with the same storage, verify the recorded IDs and download
an unchanged base artifact. Verify a consistent backup by restoring it to an
isolated destination before relying on it; do not overwrite the live service
for an acceptance test.

For an existing run with a failed evaluation/upload, fix the cause and run
`make resume-workflow RUN_DIR=... CONFIG=...`. Record the resulting local
`workflow.json`, CLI exit status and remote workflow tags. Check that no inference
ran again and IDs were retained. Partial inference must remain failed even if
publication now succeeds. Do not interrupt a live experiment just to simulate
a failure; the local integration suite already exercises these failures.

## Record to complete

| Evidence | Value |
| --- | --- |
| Date and operator | Pending |
| Git revision / dirty state | Pending |
| Hosting account, host and config | Pending |
| Slurm job ID, allocated node and check logs | Pending |
| Job tracking URI and diagnostic Run ID | Pending |
| Second account and Scratch permission evidence | Pending |
| Client config, cache and connection-check result | Pending |
| Parent/model Run IDs and before/after artifact hashes | Pending |
| First and repeated evaluation report/exit status | Pending |
| Backup location and restore verification | Pending |
| Recovery outcome / remaining limitations | Pending |
