# Inference runner and result files

`nlp_project.models.runner.run_inference` runs the Qwen and InternVL adapters on
the exact same ordered `InferenceInput` tuple. It loads one adapter at a time,
calls it once per input, and closes it before moving on. The [pipeline and CLI](pipeline-cli.md) validate modes and model selection
before invoking this library function. Smoke and pilot may select one model;
main requires both.

## Running locally with fake adapters

```python
from pathlib import Path

from nlp_project.data.loader import load_dataset
from nlp_project.models.config import load_model_config
from nlp_project.models.inputs import build_inference_inputs
from nlp_project.models.runner import run_inference

config = load_model_config("configs/models.toml")
dataset = load_dataset("questions.csv", "variants.csv", "images")
inputs = build_inference_inputs(dataset)
summary = run_inference(
    inputs=inputs,
    adapters=(qwen_adapter, internvl_adapter),
    output_dir=Path("runs/smoke-001"),
    generation=config.generation,
    runtime=config.runtime,
)
print(summary.results_path, summary.status)
```

Adapter construction does not load weights. Supply fake adapters in unit tests
to exercise the runner without Torch, model downloads or GPUs. The output
directory must not already exist; this prevents accidental overwrite. Create a
new, unique directory for every run.

## Output files

Each run directory contains:

- `metadata.json`: schema version, run times and status, generation/runtime
  settings, prompt version/instruction, SHA-256 of the ordered input manifest,
  model IDs and revisions, loading times, row/error counts and close errors.
- `configuration.json`: resolved generation/runtime/preprocessing configuration,
  selected models/revisions, execution mode, full shared prompt, and tracking
  settings. This snapshot is saved locally even with tracking disabled.
- `results.jsonl`: one JSON object per model/input pair, written and flushed as
  each input completes. For a dataset with `n` inputs, a finished run with both models has `2n`
  rows, including failed or missing answers.

Each result row contains model ID and revision, original/map/variant IDs,
perturbation type, image path, question and rendered prompt, prompt version,
status, unnormalized raw answer, generated token count, token-limit flag and
elapsed seconds. Exceptions are recorded as `error_type` and `error_message`;
raw answer stays `null` for errors. Whitespace-only outputs keep their original
text and have status `missing`; non-empty outputs have status `success`.
Reference answers and annotations do not enter result rows or model prompts;
join to prepared data by the preserved IDs during scoring.

The manifest is written atomically and updated as the run proceeds. Catchable
interruptions record `interrupted`; fatal exceptions record `failed`. Completed
JSONL rows remain intact and the count reflects rows flushed so far. An
uncatchable kill can leave a `running` manifest. The runner does not overwrite or
resume a partial run. A load failure creates an error row for every input for
that model, closes it, then proceeds to the other adapter. A generation error
affects only that row. The final summary uses `complete_with_errors` when any
input is missing/failed or adapter cleanup reports an error.

This component does not enforce final sample size or variant-review status,
normalize answers, score correctness, retry failures, or run
statistical analysis. Those remain in later pipeline stages. The configured
output limit is recorded as provisional until the calibration pilot changes it.

## Optional MLflow tracking

Tracking is disabled by default. Enable it with the [CLI flags](pipeline-cli.md#optional-tracking)
or a `TrackingConfig` passed to the runner. The optional client is imported only
for enabled execution. A missing client dependency fails before weights are
loaded or an output directory is created. Dry-run never constructs the client.

Each execution creates one parent run and a child run for each selected model
in the configured MLflow experiment. An existing experiment is reused by name;
a missing experiment is created with the server's default artifact destination.
No global active-run or tracking-URI state is changed.

The local manifest uses schema version 2 and stores MLflow experiment ID,
parent run ID, child IDs keyed by model ID, tracking status and tracking errors
under `tracking`. Each run ID is saved immediately after creation, before model
loading. Local files remain on the machine executing inference. MLflow receives
copies, so choosing a persistent server output directory retains both copies.

Parent and model runs record execution mode, ordered input fingerprint, prompt
version and prompt SHA-256, generation settings, device, and precision. Model
children additionally record model ID, revision, remote-code setting and
preprocessing. Git revision/dirty state and `SLURM_JOB_ID` are recorded in local
metadata and MLflow tags when available. Git metadata describes the execution
working directory; a dirty checkout is explicitly marked. The input fingerprint
covers IDs, questions, paths and variant relationships, not image bytes or
reference-answer contents.

Per-model metrics include load time, total model runtime (loading, generation,
local writes and cleanup), result count, missing answers, error rows, cleanup
errors, token-limit hits, and the number of non-null token-limit observations.
Unknown token-limit flags are not treated as known negatives. Parent metrics
aggregate counts and include elapsed experiment runtime before final uploads.
Missing answers and exceptions remain distinct counts and remain result rows.

The parent receives `configuration.json`, `results.jsonl`, and final
`metadata.json` as artifacts. The configuration snapshot contains the full
prompt; it is not squeezed into a length-limited MLflow parameter. Results
include every rendered per-input prompt. No model weights are uploaded.

| Local inference state | MLflow state | Meaning |
| --- | --- | --- |
| `complete` | `FINISHED` | Every planned answer is non-empty, without model or cleanup errors |
| `complete_with_errors` | `FAILED` | Execution finished, with missing answers, model errors, or cleanup errors |
| `failed` | `FAILED` | A fatal execution error stopped processing |
| `interrupted` | `KILLED` | Ctrl+C, `SystemExit`, or handled SIGTERM stopped processing |
| `pending` on abort | `KILLED` | A selected model never started |

A failed model still allows the other model to run. The parent fails if any
child fails; a successful child remains `FINISHED`. A token-limit hit is logged
for calibration review and does not alone change the inference state.
Adapters are closed in `finally` blocks, including on interrupts and write
errors. The runner temporarily handles SIGTERM in the main thread and restores
the previous handler afterward. SIGKILL, abrupt node loss, and unwritable
storage cannot guarantee final metadata or remote termination.

Remote logging errors are recorded separately under `tracking.errors` and
reported as warnings. After the first remote failure, further remote calls
stop while inference continues locally. Thus inference may be `complete` while
tracking is `error`; remote runs may remain `RUNNING` or have incomplete
artifacts. HTTP connect/read timeouts default to 5 seconds with zero automatic
retries. Use the [upload command](tracking-recovery.md) to recover saved runs
after restoring the connection. Saved execution UUIDs allow creation-response
reconciliation; a successful upload leaves a checksum receipt for repeat calls.

## Tracking verification

`tests/test_runner_tracking.py` uses fake adapters and a mocked MLflow client.
It verifies hierarchy, immediate ID persistence, parameters, provenance,
per-model metrics, exact final artifact contents, partial model failures,
missing answers, cleanup failures, interrupts, SIGTERM, write errors, and
connection failures. CLI tests cover one or both selected models with tracking.
These checks do not start an MLflow server or load any model weights.

The separately enabled [local integration tests](tracking-integration-tests.md)
verify the same pipeline against a temporary real MLflow server, still using
fake adapters throughout.

## Local fake-adapter verification

`tests/test_model_runner.py` writes temporary metadata and JSONL with fake
Qwen/InternVL configurations. It checks shared input coverage/order, success,
missing and error rows, load failure preservation, lifecycle calls, metadata,
and rejection of an existing output directory. It does not initialize a model
or read an image.
