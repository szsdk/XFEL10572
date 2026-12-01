#!/bin/bash
#SBATCH --partition=upex
#SBATCH --constraint=H200
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=assets/results/tsne_2d_emc/expanded-r40-400/%x-%A_%a.log
set -eu
source runtime/tsne_2d_emc/env.sh
exec .venv/bin/python runtime/tsne_2d_emc/expanded/stages.py "$1" "$2" "$3" "${SLURM_ARRAY_TASK_ID:-0}" "${4:-1}"
