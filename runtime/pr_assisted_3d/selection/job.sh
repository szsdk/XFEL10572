#!/bin/bash
set -euo pipefail
umask 027
source runtime/tsne_2d_emc/env.sh
if [[ "$1" == emc || "$1" == score || "$1" == fit ]]; then
    module load maxwell cuda/12.3
    nvidia-smi -L
fi
exec .venv/bin/python -m xfel10572.pr3d.selection "$@" --chunk "${SLURM_ARRAY_TASK_ID:-0}"
