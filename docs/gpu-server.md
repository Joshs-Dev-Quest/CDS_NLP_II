# GPU server smoke jobs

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
experiment. See the [Qwen adapter](components/qwen-adapter.md) and
[InternVL adapter](components/internvl-adapter.md) guides for model-specific
details.

For full tracked experiments, SSH tunnelling, and a connectivity check from
inside a Slurm allocation, see [MLflow server execution](components/mlflow/server-execution.md).
The prepared scripts are `scripts/check_mlflow.sh` and
`scripts/run_experiment.sh`.
