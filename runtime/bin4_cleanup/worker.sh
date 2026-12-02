#!/bin/bash
#SBATCH --partition=upex
#SBATCH --constraint=H200
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=assets/results/bin4_cleanup/v1/validation/gpu-%A_%a.log
set -eu
source runtime/tsne_2d_emc/env.sh
.venv/bin/python runtime/bin4_cleanup/check_worker.py --shards 4 --shard "$SLURM_ARRAY_TASK_ID"
