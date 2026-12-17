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

# make sbatch-experiment exports the root because Slurm executes a spooled copy.
# Direct sbatch users should submit from the repository root as before.
project_root="${WORKFLOW_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}}"
srun uv run --project "$project_root" --locked --group inference --group tracking \
    python -m nlp_project.workflow_commands experiment "$@"
status=$?
echo "Experiment exit code: $status"
exit "$status"
