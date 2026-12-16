# Pipeline and command line

Run commands from the repository root. With no arguments, `python -m nlp_project`
loads the prepared CSV files and prints counts, preserving the original loader
workflow. Inference is explicitly selected with `--mode`.

## Modes

| Mode | Inputs | Checks |
| --- | --- | --- |
| `load` (default) | All prepared data | Existing loader validation |
| `smoke` | First original, without its variants | Non-empty prepared sample and valid configuration |
| `pilot` | All inputs in the supplied prepared sample | Same validation, provisional token limits allowed |
| `main` | All final originals and variants | Complete sample, both models, calibrated token limit |

Pilot mode executes the supplied inputs and records times/token counts. The
calibration report and runtime extrapolation are provided by the
[pilot script](pilot.md); running pilot mode alone does not prove the output
limit is calibrated.

## Dry run

```sh
uv run --locked python -m nlp_project \
  --mode pilot --dry-run \
  --config configs/models.toml \
  --questions-csv data/processed/original_questions.csv \
  --variants-csv data/processed/question_variants.csv \
  --image-dir data/raw/images \
  --models qwen internvl \
  --output-dir runs/pilot-001
```

This validates configuration, records, links and image file paths and prints a
JSON execution plan. It never constructs adapters, loads weights, accesses CUDA,
creates output directories or decodes images. Main dry runs also enforce the
final-dataset checks and reject provisional output limits. Dry-run cannot
establish GPU compatibility or actual image decodability.

## Execute on the GPU server

```sh
uv run --locked --group inference python -m nlp_project \
  --mode smoke --models internvl --output-dir runs/smoke-internvl-001

uv run --locked --group inference python -m nlp_project \
  --mode pilot --models qwen internvl --output-dir runs/pilot-001

uv run --locked --group inference python -m nlp_project \
  --mode main --config configs/models.toml --output-dir runs/main-001
```

Use the same input path flags as in the dry run to select another sample. If
`--output-dir` is omitted, the pipeline creates a new timestamp/UUID directory
under `runs/`. Existing destinations are rejected. Model selection accepts
`qwen`, `internvl`, or both for smoke/pilot; main always requires both.
Configuration is recorded in the manifest alongside the execution mode and
selected model preprocessing. See [result storage](results.md).

The command exits with 0 for success, 1 for a completed run containing errors
or missing answers, and 2 for preflight/argument errors. Errors raised during
model loading and generation are preserved as rows by the runner.

For the standard Slurm workflow, `make sbatch-experiment` also runs local
evaluation and publishes its metrics/reports after inference. It honors the
saved `[evaluation] enabled` setting (default `true`). A failed evaluation or
upload causes a nonzero job exit code even when inference is `complete`.
`RUN_DIR/workflow.json` contains stage statuses. Use
`make resume-workflow RUN_DIR=...` or `--upload-results RUN_DIR` to retry from
the saved snapshots without inference. Direct inference CLI calls stay
inference-only; library users can enable orchestration via
`run_experiment(..., postprocess=True)` and inspect `RunSummary.workflow_status`.

## Main completeness checks

The final sample must contain exactly 150 originals with 50 of each map type.
Every original must have exactly three paraphrases and three noise variants,
with one deletion, duplication and transposition. It may have zero or one
inversion. Non-inversion reference answers must match the original. The loader
also enforces schema fields, valid reasoning labels, explicit legend annotations,
unique IDs, links and image paths. The configuration must have
`output_limit_provisional=false` following an actual calibration pilot.

The current schema does not identify which originals are suitable for inversion
or record two independent reviewer approvals. Confirm those during data
preparation; structural validation cannot certify them. Main mode counts the
provided inversions and sends the same entire input collection to both models.

Python callers can keep using `run_pipeline(...)` for data loading, or use
`run_experiment(...)` with the same options as the CLI for validated execution.

## Optional tracking

Use `--tracking`, `--tracking-uri`, `--experiment-name`, and `--run-name` to
configure an MLflow plan. Tracking defaults to disabled; `MLFLOW_TRACKING_URI`
is used only when tracking is explicitly enabled and no URI flag is provided.
Dry-run includes the resolved settings without importing MLflow or contacting
the server. For execution, install both the `inference` and `tracking` groups:

```sh
uv run --locked --group inference --group tracking python -m nlp_project \
  --mode pilot --tracking --tracking-uri http://127.0.0.1:15000 \
  --experiment-name map-vqa-robustness --run-name pilot-001 \
  --output-dir runs/pilot-001
```

The URI must be reachable from the machine running the experiment. Port 15000
is an example for an already-established tunnel. Local result files are retained
on that machine while copies are uploaded to MLflow.
See [tracking configuration](../mlflow/configuration.md) for details.

Use `--tracking-timeout SECONDS` to change the default 5-second HTTP timeout.
After a connection failure, `--upload-results RUN_DIRECTORY` uploads saved files
using the `tracking` group alone, without inference. It also accepts `--dry-run`.
See [tracking recovery](../mlflow/recovery.md) for retries and exit codes.
