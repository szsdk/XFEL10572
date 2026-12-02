#!/bin/bash
#SBATCH --partition=upex
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -eu
source runtime/tsne_2d_emc/env.sh
export MPLBACKEND=Agg
.venv/bin/python runtime/tsne_2d_emc/cleanup_v2/compare.py
if [[ "${XFEL10572_STUDY:-v2}" == reject388 ]]; then
    .venv/bin/python runtime/tsne_2d_emc/reject388/model245.py
fi
.venv/bin/python runtime/tsne_2d_emc/cleanup_v2/validate.py
