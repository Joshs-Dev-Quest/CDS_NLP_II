#!/bin/bash

#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --time=00:10:00
#SBATCH --job-name=check-mlflow
#SBATCH --partition=students
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=a100:1

# Submit from the repository root. GPU placement matches the experiment;
# the check itself does not use the GPU or install inference dependencies.
srun uv run --locked --group tracking python scripts/check_mlflow.py \
    --tracking-uri "${MLFLOW_TRACKING_URI:-http://127.0.0.1:15000}" "$@"
status=$?
echo "Connectivity exit code: $status"
exit "$status"
