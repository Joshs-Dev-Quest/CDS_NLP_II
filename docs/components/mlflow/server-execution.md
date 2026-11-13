# Alternative: laptop-hosted MLflow and reverse SSH tunnelling

For MLflow running **on Palladium**, use the short
[Palladium quick start](palladium-quickstart.md): `make mlflow` on the server,
`ssh -L` on your laptop, then the Slurm check against port 5000. The workflow
below instead hosts MLflow on your laptop and uses `ssh -R`.

## Start MLflow on your computer

From your local checkout:

```bash
make mlflow MLFLOW_PORT=5050
```

Keep this terminal open and open <http://127.0.0.1:5050> in your browser.
Your computer must stay awake for tracking uploads. Port 5050 is used throughout
this guide; select another free port if needed. See [local storage](local-server.md).

## Open a reverse SSH tunnel from your computer

In a second terminal **on your computer**, connect using your working SSH login:

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -R 15000:127.0.0.1:5050 karczmmichal@palladium
```

Keep this terminal open too. On the SSH destination, `127.0.0.1:15000` now
forwards requests through your computer to MLflow on `127.0.0.1:5050`.
The two ports can differ. If remote port 15000 is occupied, choose another port
and update the tracking URI. `ExitOnForwardFailure` detects failure to establish
the listener; it does not prove that MLflow itself is reachable. See [OpenSSH](https://man.openbsd.org/ssh.1).

## Check connectivity from inside a Slurm job

On Palladium, from the repository root:

```bash
sbatch scripts/check_mlflow.sh
```

The script uses `mlflow.job_tracking_uri` from the selected workflow configuration
(via `CONFIG` or `--workflow-config`), with tracking environment overrides.
For the laptop-hosted alternative, explicitly set the reverse-tunnel endpoint:

```bash
sbatch scripts/check_mlflow.sh --tracking-uri http://127.0.0.1:15001
```

The check uses the `tracking` dependency group only. It creates a small run in
`map-vqa-connectivity`, logs `connectivity_ok=1`, uploads `connectivity.txt`,
downloads it for comparison, reads the metric back, and marks the run finished.
Its JSON output includes hostname, Slurm job ID, tracking URI, and MLflow run ID.
No dataset, model weights, inference dependencies, or GPU computation are used.

The Slurm check reserves one A100 to select the same kind of node as the
experiment. It requests 1 CPU, 2 GB host memory, and 10 minutes. First use may
install dependencies. Adjust the allocation to your cluster. The experiment job
requests 1 A100, 16 CPUs, 200 GB host memory, and 90 minutes; models run
sequentially. Adjust the time after the runtime pilot.

Read `slurm-check-mlflow-<job-id>.out` and `.err`. Success prints
`Connectivity exit code: 0`. Failure returns a nonzero job exit code. If a
connection fails after run creation, the dummy run ID is included in the error;
loss of connectivity can leave that run marked `RUNNING`.

You can also check manually **inside an existing allocation**:

```bash
srun uv run --locked --group tracking python scripts/check_mlflow.py \
  --tracking-uri http://127.0.0.1:15000
```

### If the compute node differs from the SSH destination

Loopback addresses belong to individual machines. A tunnel listening on the
login node is not listening on a different compute node. A successful check
from a login shell therefore does not establish connectivity for a GPU job.
Compare the check's printed hostname with your SSH destination and the
experiment's Slurm node allocation. A later job can receive a different node.

If cluster policy permits SSH to an allocated compute node through the login
host, first reserve an allocation on the server and identify its node:

```bash
salloc --partition=students --time=1:30:00 --mem=200G \
  --cpus-per-task=16 --gpus=a100:1
srun hostname
```

Keep that allocation open. Open the reverse tunnel directly to the printed node
from your computer:

```bash
ssh -J USER@LOGIN_HOST -N -o ExitOnForwardFailure=yes \
  -R 15000:127.0.0.1:5050 USER@ALLOCATED_COMPUTE_NODE
```

Replace the uppercase placeholders with your actual login and allocated host.
Run the manual `srun ... scripts/check_mlflow.py` check in that allocation.
After it succeeds, run inference in the **same allocation**:

```bash
srun uv run --locked --group inference --group tracking python -m nlp_project \
  --mode pilot --tracking --tracking-uri http://127.0.0.1:15000 \
  --output-dir "runs/pilot-${SLURM_JOB_ID}"
```

Do not submit another unconstrained batch job and assume it will land on that
same node. Exit the allocation when finished.
If node access or forwarding is restricted, use the cluster's supported route
or run inference with tracking disabled and [upload its saved results](recovery.md)
later from a machine that can reach MLflow. Confirm the route with the cluster
administrator rather than assuming a login-node loopback URI works elsewhere.

## Submit an experiment

After a successful in-job check, submit from the server repository root:

```bash
sbatch scripts/run_experiment.sh
```

The checkout's personal `config.toml`, when present, supplies mode, model config,
prepared CSVs, images, run root, and the job tracking endpoint. Make submission
accepts `CONFIG=...` consistently. For legacy direct submission without a config,
pilot mode, both models, `configs/models.toml`, `data/processed/` CSVs,
`data/raw/images/`, and `runs/pilot-<job-id>/` are retained. Tracking now uses the
shared server endpoint default; port 15000 must be explicitly configured.
The run name includes the job ID. Dependencies and
pinned model weights may be downloaded when this experiment runs.

Pass CLI overrides after the script name:

```bash
sbatch scripts/run_experiment.sh \
  --questions-csv /persistent/data/original_questions.csv \
  --variants-csv /persistent/data/question_variants.csv \
  --image-dir /persistent/data/images \
  --tracking-uri http://127.0.0.1:15000 --tracking-timeout 10 \
  --output-dir /persistent/results/pilot-001
```

The output directory must be new. For smoke mode or one selected model:

```bash
EXPERIMENT_MODE=smoke sbatch scripts/run_experiment.sh --models internvl
```

After calibration and final dataset preparation:

```bash
EXPERIMENT_MODE=main sbatch scripts/run_experiment.sh
```

The effective mode is selected by `--mode`, then `EXPERIMENT_MODE`, then the
configuration, so default names and directories remain consistent. Main mode checks both model selection, structural dataset
completeness, and a calibrated output limit. Confirm reviewer approvals manually
during data preparation. Submit from the repository root; the scripts
use Slurm's submission working directory and preserve the command's exit code.
See [Slurm submission semantics](https://slurm.schedmd.com/sbatch.html).

For an input/configuration dry-run without weights or a GPU allocation, use
the [pipeline CLI](../pipeline/cli.md#dry-run) directly on either checkout.
Do not submit an expensive GPU job only to validate input paths.

## Interpret runs in the UI

Open your computer's MLflow URL and select `map-vqa-robustness`. Find the parent
run named `pilot-<job-id>` (or the selected run name). Expand its children, or
use their parent-run tag to find them. There is one child per selected model.

| UI field | Interpretation |
| --- | --- |
| Parameters | Model revisions, greedy decoding, precision, preprocessing, and input/prompt fingerprints |
| Tags | Git provenance, Slurm job ID, execution mode, and local run ID |
| Metrics | Per-model counts, timing, missing/error counts, and token-limit observations |
| Parent artifacts | Inference files and snapshots, `evaluation/metrics/...` reports, and `workflow.json` |
| `FINISHED` | Model child: successful inference; managed workflow parent: successful inference, evaluation (if enabled), and publication |
| `FAILED` | Inference or evaluation failure; inspect `workflow.json`, local status and error rows |
| `KILLED` | Handled interruption, or a selected model that never started |

Metrics and final artifacts are sent during finalization; a run can stay
`RUNNING` throughout model inference. A successful model child stays finished
even if the other fails. A token-limit hit is a calibration flag and does not
alone mark the run failed. These metrics do not establish scientific accuracy;
the managed Slurm workflow now computes evaluation after inference and publishes
its reports automatically. The parent is finalized only after publication.
Inspect `workflow_status`, `evaluation_status`, and `upload_status` on the
parent, or the local `workflow.json`. Use `make resume-workflow RUN_DIR=...`
after a postprocessing failure; no new inference is performed.

Inference and tracking statuses are independent. If your computer sleeps or
the tunnel breaks, the server continues writing local results. Check
`metadata.json` for `status`, `tracking.status`, and `tracking.errors`; a remote
run might remain `RUNNING` even though local inference finished. Reconnect and
upload the directory:

```bash
uv run --locked --group tracking python -m nlp_project \
  --upload-results runs/pilot-12345 \
  --tracking-uri http://127.0.0.1:15000
```

Replace `12345` with the actual job ID. Recovery reuses saved MLflow IDs and
retains server files. See [recovery details](recovery.md). For job logs and
Slurm status commands, see the [GPU server guide](../../setup/server-validation.md#logs-and-status).
