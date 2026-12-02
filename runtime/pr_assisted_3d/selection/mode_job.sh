#!/bin/bash
set -euo pipefail
umask 027
source runtime/tsne_2d_emc/env.sh
module load maxwell cuda/12.3
exec .venv/bin/python -m xfel10572.pr3d.selection.mode_review refit "$@" \
  --task "${SLURM_ARRAY_TASK_ID:?}"
