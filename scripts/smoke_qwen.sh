#!/bin/bash

#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --time=1:30:00
#SBATCH --job-name=smoke-qwen
#SBATCH --partition=students
#SBATCH --mem=200G
#SBATCH --cpus-per-task=16
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=a100:1

# Submit from the repository root on the server:
# sbatch scripts/smoke_qwen.sh /path/to/map.png "Which location is north of the station?"
# One GPU is used by the adapter (cuda:0 within the Slurm allocation).

# First execution may install dependencies and download the pinned model weights.
exec srun uv run --locked --group inference python scripts/smoke_qwen.py \
    --run-gpu-smoke \
    --image ~/../../scratch/NLP-MapVerse/data/imgs/233.png   \
    --question "Which location is north of the station?"
