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

The manifest is written atomically and updated as the run proceeds. A process
interruption can leave a `running` manifest; completed JSONL rows remain intact
and the count reflects rows flushed so far. The runner does not overwrite or
resume a partial run. A load failure creates an error row for every input for
that model, closes it, then proceeds to the other adapter. A generation error
affects only that row. The final summary uses `complete_with_errors` when any
input is missing/failed or adapter cleanup reports an error.

This component does not enforce final sample size or variant-review status,
normalize answers, score correctness, retry failures, use MLflow, or run
statistical analysis. Those remain in later pipeline stages. The configured
output limit is recorded as provisional until the calibration pilot changes it.

## Local fake-adapter verification

`tests/test_model_runner.py` writes temporary metadata and JSONL with fake
Qwen/InternVL configurations. It checks shared input coverage/order, success,
missing and error rows, load failure preservation, lifecycle calls, metadata,
and rejection of an existing output directory. It does not initialize a model
or read an image.
