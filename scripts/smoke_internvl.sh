#!/bin/bash

#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --time=1:30:00
#SBATCH --job-name=smoke-internvl
#SBATCH --partition=students
#SBATCH --mem=50G
#SBATCH --cpus-per-task=16
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=a100:1

# Submit from the repository root; optional args override the defaults:
# sbatch scripts/smoke_internvl.sh /path/to/map.png "Which location is north of the station?"
# One GPU is used by the adapter (cuda:0 within the Slurm allocation).

# First execution may install dependencies and download the pinned model weights.
smoke_image="${1:-${HOME}/../../scratch/NLP-MapVerse/data/imgs/233.png}"
smoke_question="${2:-Which location is north of the station?}"

srun uv run --locked --group inference python scripts/smoke_internvl.py \
    --run-gpu-smoke \
    --image "$smoke_image" \
    --question "$smoke_question"
status=$?
echo "Inference exit code: $status"
exit "$status"
