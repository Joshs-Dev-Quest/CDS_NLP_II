# Inference runner and result files

`nlp_project.models.runner.run_inference` runs the Qwen and InternVL adapters on
the exact same ordered `InferenceInput` tuple. It loads one adapter at a time,
calls it once per input, and closes it before moving on. The [pipeline and CLI](cli.md) validate modes and model selection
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

Runs started through `run_experiment` or the main CLI also contain:

- `inputs/original_questions.csv` and `inputs/question_variants.csv`: exact bytes
  used to construct inference inputs, including evaluation reference answers.
- `inputs/models.toml`: the exact model settings read at run start.
- `inputs/manifest.json`: `schema_version=1`, SHA-256 and byte length for each
  source file, and SHA-256 of the effective `configuration.json`.

Sources are read once into memory; parsing and snapshots use the same bytes.
The snapshot and its metadata reference exist before the first model loads.
`configuration.json` has `schema_version=1` and includes effective model/prompt
settings and tracking options. Pipeline runs add `experiment` with resolved
source/image/output paths, selected model names, workflow-config source path,
and the configured evaluation switch. Explicit CLI/environment choices are
reflected in these resolved values; the personal workflow file is not copied
as if it were the effective experiment configuration.

`metadata.evaluation_inputs` records snapshot version 1 and the manifest's
SHA-256. These additions retain metadata schema version 2, so existing run IDs
and recovery remain compatible. Snapshots and effective configuration are
validated before evaluation/upload, and are never rewritten during retries.
They are uploaded under the parent run, retaining the `inputs/` artifact path.
Old runs and low-level `run_inference` callers that provide no source snapshot
remain evaluable with explicitly supplied original CSVs; missing/corrupt files
of a declared snapshot cause an error rather than falling back to current data.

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

Tracking is disabled by default. Enable it with the [CLI flags](cli.md#optional-tracking)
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

This mapping describes inference-only runs and the managed workflow's model
children. The managed workflow parent remains unfinalized until local evaluation
and publication finish; evaluation failure also causes a `FAILED` parent even
if every model child succeeded. See the workflow status section below.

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
retries. Use the [upload command](../mlflow/recovery.md) to recover saved runs
after restoring the connection. Saved execution UUIDs allow creation-response
reconciliation; a successful upload leaves a checksum receipt for repeat calls.

## Tracking verification

`tests/test_runner_tracking.py` uses fake adapters and a mocked MLflow client.
It verifies hierarchy, immediate ID persistence, parameters, provenance,
per-model metrics, exact final artifact contents, partial model failures,
missing answers, cleanup failures, interrupts, SIGTERM, write errors, and
connection failures. CLI tests cover one or both selected models with tracking.
These checks do not start an MLflow server or load any model weights.

The separately enabled [local integration tests](../mlflow/integration-tests.md)
verify the same pipeline against a temporary real MLflow server, still using
fake adapters throughout.

## Local fake-adapter verification

`tests/test_model_runner.py` writes temporary metadata and JSONL with fake
Qwen/InternVL configurations. It checks shared input coverage/order, success,
missing and error rows, load failure preservation, lifecycle calls, metadata,
and rejection of an existing output directory. It does not initialize a model
or read an image.

## JSONL field reference

Each line is a complete UTF-8 JSON object. Raw answers retain whitespace. IDs
use separate original/variant namespaces and must not be split on colons.

| Field | Type | Meaning |
| --- | --- | --- |
| `model_id`, `model_revision` | string | Model identity and exact pinned revision |
| `input_id` | string | `original:<question_id>` or `variant:<variant_id>` |
| `original_question_id`, `map_id` | string | Links to the prepared original and map |
| `variant_id` | string or null | Null for an original |
| `perturbation_type` | string or null | `paraphrase`, `character_noise`, `inverse_relation`, or null for an original |
| `question` | string | Verbatim input text |
| `image_path` | string | Absolute resolved source-image path on the execution machine |
| `prompt_version`, `prompt` | string | Shared prompt version and rendered text |
| `status` | string | `success`, `missing`, or `error` |
| `raw_answer` | string or null | Unnormalized output; null on an exception |
| `generated_tokens` | nonnegative integer or null | New tokens including special tokens; null when unavailable |
| `hit_token_limit` | boolean or null | Conservative cap-hit observation; null means unknown |
| `duration_seconds` | nonnegative number | Wall-clock duration of the row's attempt, excluding model loading |
| `error_type`, `error_message` | string, present on error | Exception class/message; no answer is invented |

Missing answers remain rows with their raw text. A load exception creates an
error row for every affected input. Fatal interruption can leave fewer rows;
an absent row is not a successful answer. Map type, answer type, reasoning,
legend annotation and references remain in prepared data, joined by IDs for
evaluation. Raw results do not contain normalized answers or research scores.
[Original Accuracy](../evaluation/original-accuracy.md) can be calculated
afterwards into separate evaluation files and logged to MLflow.

## Metadata and configuration reference

`metadata.json` has `schema_version=2`:

| Fields | Meaning |
| --- | --- |
| `run_id`, `execution_mode`, `status` | Local directory name, mode and inference state |
| `started_at`, `finished_at` | UTC ISO timestamps; finish is null while running |
| `input_count`, `result_count` | Inputs per model and total written result rows |
| `error_count`, `missing_count`, `close_error_count` | Exception rows, empty outputs and cleanup failures, counted separately |
| `token_limit_hits`, `token_limit_observations` | True cap flags and number of non-null flags |
| `runtime_seconds` | Elapsed experiment time before final tracking uploads |
| `input_sha256` | Hash of ordered input metadata, including paths, IDs, text and variant relationships |
| `prompt_version`, `prompt_instruction`, `prompt_sha256` | Full shared instruction and provenance |
| `generation`, `runtime` | Resolved configuration |
| `git_revision`, `git_dirty`, `slurm_job_id` | Execution provenance; null when unavailable |
| `models` | Ordered model identities/revisions, preprocessing, statuses, per-model load/runtime/counters and optional `close_error` |
| `tracking` | Enabled settings, independent tracking status, experiment/parent/child IDs and tracking errors; execution UUID is added when tracking starts |
| `evaluation_inputs` | Optional snapshot version and SHA-256 of `inputs/manifest.json` |
| `execution_error` | Present after a fatal exception or handled interruption |

The input hash excludes image bytes and reference answers. The same content
under a different absolute path can have another fingerprint. Keep the prepared
dataset and unchanged images with the run records. The separate source snapshots
preserve reference answers and have their own byte-level checksums; image bytes
are still not copied or hashed. `RunSummary.error_count`
includes cleanup failures; metadata keeps row and cleanup errors separately.

`configuration.json` snapshots selected model identity/revision/preprocessing,
generation/runtime, execution mode, full prompt and original tracking settings.
Recovery can change metadata's tracking fields while preserving this original
configuration and JSONL bytes.

## Inference and upload states

Inference states are `running`, `complete`, `complete_with_errors`, `failed`,
and `interrupted`. Model records start `pending`. `complete` means non-empty
outputs without recorded model/cleanup errors, not scientific correctness.
Cap flags alone do not fail the run; review them for calibration.

Tracking independently uses `disabled`, `running`, `complete`, or `error`.
After an acknowledged upload, `.mlflow-upload.json` stores a checksum receipt.
Recovery also leaves `.upload.lock` for advisory locking. Keep these alongside
the three primary files; their presence does not indicate active inference or
an upload. See [recovery](../mlflow/recovery.md) for details.

## Automatic batch workflow

The Slurm wrapper requests `run_experiment(..., postprocess=True)`. It performs
inference, closes model adapters, runs the existing `evaluate_metrics` locally,
then uploads inference files, evaluation metrics/reports, and `workflow.json`.
`[evaluation] enabled = true` is the default; `false` skips scoring. Direct
inference CLI/library calls retain their inference-only behavior by default.

`workflow.json` has schema version 1 and three independent stages:

| Stage | Meaning |
| --- | --- |
| `inference.status` | Original metadata status, including `complete_with_errors` or `interrupted` |
| `evaluation.status` | `pending`, `running`, `complete`, `error`, `interrupted`, or `disabled`; errors include type/message |
| `upload.status` | `pending`, `running`, `complete`, `error`, `interrupted`, or `disabled`; acknowledges all requested publication |

The overall status is `complete` only if inference is `complete` and all
requested postprocessing stages succeeded. Otherwise it is `failed` or
`interrupted`; ongoing work is `running`. Partial inference is still evaluated,
with failures counted by the existing scoring rules, and published for diagnosis,
but cannot become a successful workflow. Evaluation errors retain raw outputs
and are published as a failed workflow when the server is reachable.
If MLflow is unavailable, local evaluation still runs and its files remain.

The parent carries `workflow_status`, `inference_status`, `evaluation_status`,
and `upload_status` tags. A `FINISHED` parent is set after reports and status
publication, while model children reflect inference alone. If a connection is
lost, remote status can be stale; local `workflow.json` records the last
acknowledged outcome. SIGKILL/node loss can leave pending/running entries.

`metadata.status` always describes inference. `metadata.tracking.status` and
`.mlflow-upload.json` acknowledge only inference artifacts, not the complete
workflow. `workflow.json` is published separately so retries can update status
without changing immutable source/configuration bytes or their checksums.
`make resume-workflow RUN_DIR=...` re-evaluates saved outputs on CPU and retries
publication using the same run IDs. The saved evaluation switch applies;
current config values do not rewrite how the original run was configured.
An interrupted/failed inference remains interrupted/failed after recovery.

Pilot reports (`report.json`, `report.md`, `long-answer-review.csv`) are separate
outputs and are not automatically included in the runner's three-file upload.
