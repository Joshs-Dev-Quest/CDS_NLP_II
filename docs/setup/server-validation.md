# GPU server validation

**Status:** scripts, configuration, fake/mocked tests and pilot reporting are
prepared locally. Successful inference with the pinned real models and final
calibration measurements still require this procedure on the GPU server.
Historical failed jobs and an MLflow connectivity check do not establish model
compatibility. Record actual successful jobs rather than treating these command
examples as measurements.

The repository includes Slurm scripts for a one-input smoke check of each
adapter. The jobs use one A100 on the `students` partition, 16 CPUs and a
90-minute limit. The InternVL script requests 50 GB of host memory; Qwen requests
200 GB. Adjust the Slurm resource lines if the cluster requires different
limits. The adapters target `cuda:0`, which is the single GPU allocated to the
job.

## Prepare the checkout

Run from the repository root on Palladium. The server checkout must contain the
scripts and Python code you want to run. If you made changes elsewhere, commit
and push them, then pull them onto the server before submitting. Confirm that
`uv` is on `PATH` and that the prepared image path exists.

The scripts default to this local image and question:

```text
${HOME}/../../scratch/NLP-MapVerse/data/imgs/233.png
Which location is north of the station?
```

Pass another image and question as positional arguments to override both.

## Submit a job

```bash
sbatch scripts/smoke_internvl.sh
sbatch scripts/smoke_qwen.sh
```

Or give an image and question explicitly:

```bash
sbatch scripts/smoke_internvl.sh /path/to/map.png "Which location is north of the station?"
sbatch scripts/smoke_qwen.sh /path/to/map.png "Which location is north of the station?"
```

The scripts call the model smoke programs with `--run-gpu-smoke`, and run
`uv run --locked --group inference`. First use can resolve/install the locked
inference dependencies and download the pinned model files. Hugging Face uses
its default cache under `~/.cache/huggingface`; the model files must fit within
your available home quota. To inspect its size:

```bash
du -h --max-depth=1 ~/.cache/huggingface | sort -h
```

The InternVL checkpoint consists of four files totalling about 16 GB. Allow
additional room for dependencies and cache metadata. An interrupted or quota-
limited download may leave the checkpoint incomplete; retry after resolving the
storage limit. To remove the entire Hugging Face cache and download again:

```bash
rm -rf ~/.cache/huggingface
```

This removes every cached Hugging Face model for your user, so use it only when
you intend to download those files again.

## Logs and status

Slurm writes separate logs in the directory where `sbatch` was run:

```text
slurm-smoke-internvl-<job-id>.out
slurm-smoke-internvl-<job-id>.err
slurm-smoke-qwen-<job-id>.out
slurm-smoke-qwen-<job-id>.err
```

Check a running job with `squeue -j <job-id>`. If it has left the queue, try
`scontrol show job <job-id>` for its state and exit code; older records may no
longer be available, and `sacct` access depends on cluster permissions. Read
both its `.out` and `.err` files. On completion, the script prints
`Inference exit code: 0` for success and a nonzero code for failure. The smoke
program prints the model revision, settings and generated answer as JSON. An
empty answer or loading/inference error fails the job. The smoke check does not
measure scientific correctness or calibrate the provisional output limit.

`FlashAttention2 is not installed.` is an optional-dependency notice from the
pinned InternVL code. The adapter sets `use_flash_attn=False`, so this notice by
itself does not mean inference failed. Use the traceback in `.err`, the Slurm
exit state, and the script's printed exit code to diagnose the actual outcome.

These are single-input smoke jobs, not the full experiment. GPU compatibility
and the output-length/runtime pilot still need to be checked before the main
experiment. See the [Qwen adapter](../components/models/qwen.md) and
[InternVL adapter](../components/models/internvl.md) guides for model-specific
details.

## Direct smoke commands inside an allocation

Use these inside a Slurm GPU allocation (or another cluster-approved GPU job),
from the server checkout root. Replace the image path and question with a real
map and suitable question:

```bash
srun uv run --locked --group inference python scripts/smoke_qwen.py \
  --run-gpu-smoke --config configs/models.toml \
  --image /path/to/map.png --question "Which location is north of the station?"

srun uv run --locked --group inference python scripts/smoke_internvl.py \
  --run-gpu-smoke --config configs/models.toml \
  --image /path/to/map.png --question "Which location is north of the station?"
```

These load weights. Do not run them on a login shell unless cluster policy
explicitly allows it. The `.sh` wrappers submit their own allocation and default
to `configs/models.toml`; an alternative configuration uses the direct commands.

## Calibration and runtime pilot

### Prepare the sample locally

With prepared CSVs/images available in your local checkout:

```bash
uv run --locked python scripts/pilot.py prepare \
  --questions-csv data/processed/original_questions.csv \
  --variants-csv data/processed/question_variants.csv \
  --image-dir data/raw/images --config configs/models.toml \
  --output-dir pilots/calibration-001

uv run --locked python scripts/pilot.py run \
  --pilot-dir pilots/calibration-001 --dry-run
```

Inspect `plan.json`, especially longest listing/ranking candidates and coverage
gaps. Add explicit `--long-question-id` arguments when needed. The
[pilot reference](../components/pipeline/pilot.md) explains selection and review
limits. Transfer the whole prepared directory to the same relative location
in your server checkout. Images can be stored elsewhere on the server; use
the correct image-root override below. Prepared file checksums must stay intact.

### Collect actual measurements on the GPU server

On the server, validate the relocated image paths without weights:

```bash
uv run --locked python scripts/pilot.py run \
  --pilot-dir pilots/calibration-001 \
  --image-dir /persistent/maps/images --dry-run
```

Then use a GPU allocation with sufficient time/memory. To run without tracking:

```bash
salloc --partition=students --time=1:30:00 --mem=200G \
  --cpus-per-task=16 --gpus=a100:1

srun nvidia-smi
srun uv run --locked --group inference python scripts/pilot.py run \
  --pilot-dir pilots/calibration-001 --image-dir /persistent/maps/images \
  --output-dir runs/calibration-001 --run-inference
```

Adjust resource requests to cluster policy and available capacity. Exit the
allocation after the run. Both models run sequentially on the allocated GPU;
the explicit `--run-inference` permits weight loading. An uncapped pilot can
take longer than a single-input smoke job.

For a tracked batch run, first configure and verify the compute-node endpoint as
described in [hosting and experiments](../components/mlflow/palladium-quickstart.md).
Then submit from the repository root:

```bash
sbatch scripts/run_experiment.sh \
  --questions-csv pilots/calibration-001/questions.csv \
  --variants-csv pilots/calibration-001/variants.csv \
  --config pilots/calibration-001/models.toml \
  --image-dir /persistent/maps/images \
  --workflow-config "$PWD/configs/workflow.toml" \
  --output-dir runs/calibration-001
```

Use a **new output directory** for every attempt. A single-model diagnostic run
is allowed, but calibration readiness needs evidence for both models. Keep
pilot results separate from main results and retain the tested configuration.

### Report and review saved measurements

On the server, or locally after copying both the pilot and result directories:

```bash
uv run --locked python scripts/pilot.py report \
  --pilot-dir pilots/calibration-001 --run-dir runs/calibration-001 \
  --output-dir reports/calibration-001
```

Inspect JSON/Markdown counts, observed tokens, cap hits and unknowns, coverage,
measured loading/runtime, and projected sequential time. Complete the generated
long-answer review CSV against the actual maps and reference lists/rankings.
Regenerate the report with those reviews:

```bash
uv run --locked python scripts/pilot.py report \
  --pilot-dir pilots/calibration-001 --run-dir runs/calibration-001 \
  --review-csv reports/calibration-001/long-answer-review.csv \
  --output-dir reports/calibration-001-reviewed
```

If capped, incomplete, unknown, or missing evidence remains, fix the cause and
prepare a new pilot snapshot/run. A suggested larger cap needs another actual
run. Reporting itself uses no GPU. Only after both models' real evidence and
manual completeness checks justify the final limit should you update
`configs/models.toml` and clear `output_limit_provisional`. Main preflight also
requires the final dataset structure. The schema cannot certify reviewer
approvals or inversion suitability.

## Validation record

Keep a record alongside the run/report directories. Leave fields unverified
until actual evidence is available:

| Check | Local evidence | GPU/server evidence still required |
| --- | --- | --- |
| Configuration and greedy settings | Strict TOML validation; mocked forwarding tests | Confirm recorded effective settings for real pinned loads |
| Both adapters | Mocked loading, preprocessing and extraction | Successful Qwen and InternVL smoke outputs with exact revisions |
| Images and tensors | File-path checks and mocked preprocessing | Decode real maps, validate shapes/tiling and representative image sizes |
| Runtime/device/precision | Config validation only | Node, driver/CUDA details, allocated GPU, dtype and model memory behavior |
| Output limit | Provisional 1024; fake-report tests | Longest observed lists/rankings complete for both models, reviewed uncapped outputs |
| Runtime estimate | Fake timing aggregation/projection tests | Actual per-model load/row timings and representative target coverage |
| Tracking | Temporary local real-server tests, fake models | Dummy metric/artifact round trip from the actual allocated compute node |
| Main readiness | Structural checks and provisional-limit rejection | Approved data/variants, calibrated cap, preserved measurement reports |

Record date, Git revision/dirty state, Slurm job ID and node, `nvidia-smi`
output, configuration and model revisions, image/sample IDs, stdout/stderr,
result paths, report paths, and manual review conclusions. Timing estimates
are not accuracy measurements. Current inference does not implement the final
normalization, scoring, statistical tests or research report.

For full tracked experiments, SSH tunnelling, and a connectivity check from
inside a Slurm allocation, see [hosting and experiments](../components/mlflow/palladium-quickstart.md).
The prepared scripts are `scripts/check_mlflow.sh` and
`scripts/run_experiment.sh`.
