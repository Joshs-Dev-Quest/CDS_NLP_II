# Local MLflow integration tests

Run the explicitly enabled integration tests from the repository root:

```sh
make test-mlflow-integration
```

This uses uv to install locked development and `tracking-server` dependencies
in the separate, Git-ignored `.venv-mlflow-test` environment. It does not install
the `inference` group. Python 3.12 and uv are required. Dependency installation
may need internet access; test execution uses localhost HTTP and temporary
files. No existing tracking server is needed.

To run the same tests in an environment you manage yourself:

```sh
uv run --locked --group tracking-server pytest \
  --run-mlflow-integration tests/integration/test_mlflow.py -v
```

## What is verified

The fixture launches the project's configured `workflow_commands mlflow`
launcher on a dynamically chosen loopback port with one worker. Database,
artifact and log paths come from a temporary TOML file. SQLite records, artifacts, server logs, prepared
CSV fixtures, and results all live under pytest's temporary directories.
Readiness is checked with bounded HTTP requests and a startup deadline. The
server process group is terminated during fixture cleanup, including failures.
Your `.mlflow/` data and ordinary local MLflow server are not used.

The test patches both adapters with deterministic fakes and exercises the
actual dataset-to-pipeline-to-runner-to-MLflow path over HTTP. It verifies:

- One parent and two children, linked through MLflow parent-run tags.
- Pinned model revisions, greedy settings, precision, preprocessing, input and
  prompt fingerprints, and Slurm provenance.
- Result counts, missing/error counts, model runtime, and terminal states for
  successful, partially failed, and interrupted execution.
- Byte-for-byte downloads of metadata, JSONL results, and configuration through
  the proxied artifact endpoint, including the frozen CSV/model sources and manifest.
- Evaluation after overwriting original CSV sources, using only the saved snapshots.
- Re-upload using saved IDs after removing the success receipt, followed by an
  unchanged-file no-op; the remote hierarchy still contains exactly three runs.
- The connectivity CLI logging a dummy metric and uploading/downloading its
  artifact using the configured job endpoint without constructing adapters.
- Separate database and artifact locations, plus append-only server logs.
- Reevaluation by parent or model Run ID through `make evaluate`, from another
  working directory with a separate client config and no source CSVs.
- A full fake-model workflow followed by server shutdown/restart with the same
  database and artifact store, then two reader evaluations with a non-accessible
  client Scratch path. Run IDs, terminal times, parameters and base artifacts
  remain unchanged; reports are downloaded back for byte comparison and logs append.
- Automatic batch postprocessing with successful, disabled, partially failed,
  evaluation-error, and offline-server scenarios; CPU-only recovery retains
  original outputs and run IDs, and the parent reflects the full workflow.

Real inference backend imports are guarded to fail the test. Hugging Face and
Transformers are set to offline mode and visible CUDA devices are cleared. The
tests never download weights, load a model, decode input images, or require a
GPU. Only the MLflow server is real.

The hypothesis-test integration case also verifies automatic statistical
publication with a saved seed, then `make evaluate RUN_ID=...` after removing
source CSVs. It downloads JSON/HTML reports, switches seeds, disables testing,
and reselects an older cached analysis. Current MLflow statistics must reflect
that selection, with no stale p-values or changes to inference artifacts/IDs.

## Scope of the shared-access test

`test_shared_workflow_survives_server_restart` starts two successive server
processes against one temporary store. Fake adapters produce a completed run
before shutdown. After restart, a reader config uses its own cache and a
Scratch path with mode `000`; the original CSVs have also been removed.
`make evaluate RUN_ID=...` runs twice in a separate process and working directory.
The test checks the retained hierarchy, original metrics/parameters, terminal
times, all inference/input/workflow artifact bytes and the uploaded report.
It never opens the application's ordinary `.mlflow/` database.

This exercises application-level separation. Both server and client still run
under the test runner's OS user (and privileged users can bypass mode bits).
It does **not** establish SSH authentication, Slurm networking, shared-filesystem
SQLite suitability, or a real second account's permissions. Those remain in the
[Palladium acceptance record](palladium-validation.md); do not infer their
success from a green local test suite.

## Ordinary tests

`make test` and ordinary `pytest` skip the `mlflow_integration` marker. Even
collection does not import MLflow: its import occurs inside the opted-in server
fixture. The `--run-mlflow-integration` flag is independent of the legacy Docker
test flags, so enabling either set does not implicitly enable the other.

Unit tests continue to use fake adapters and mocked tracking clients. See
[runner tracking](../pipeline/results.md#optional-mlflow-tracking) and
[recovery tests](recovery.md#verification).
