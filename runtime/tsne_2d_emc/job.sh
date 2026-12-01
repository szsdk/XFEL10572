#!/bin/bash
#SBATCH --partition=upex
#SBATCH --constraint=H200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=assets/results/tsne_2d_emc/%x-%j.log
set -eu
source runtime/tsne_2d_emc/env.sh
hostname
nvidia-smi -L
.venv/bin/python runtime/tsne_2d_emc/classify.py "$1"
