#!/bin/bash

#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --time=1:30:00
#SBATCH --job-name=map-vqa
#SBATCH --partition=students
#SBATCH --mem=200G
#SBATCH --cpus-per-task=16
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=a100:1

# Submit from the repository root. Both models run sequentially on one GPU.
# Extra arguments override CLI defaults, e.g. --questions-csv /path/questions.csv.
experiment_mode="${EXPERIMENT_MODE:-pilot}"
srun uv run --locked --group inference --group tracking python -m nlp_project \
    --mode "$experiment_mode" \
    --tracking --tracking-uri "${MLFLOW_TRACKING_URI:-http://127.0.0.1:15000}" \
    --run-name "${experiment_mode}-${SLURM_JOB_ID:-manual}" \
    --output-dir "runs/${experiment_mode}-${SLURM_JOB_ID:-manual}" "$@"
status=$?
echo "Experiment exit code: $status"
exit "$status"
