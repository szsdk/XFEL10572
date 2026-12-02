#!/bin/bash
#SBATCH --partition=upex
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
set -euo pipefail
export XFEL10572_STUDY=reject388
source runtime/tsne_2d_emc/env.sh
study=runtime/tsne_2d_emc/cleanup_v2
result=$(realpath assets/results/tsne_2d_emc/cleanup-v2-reject388-r40-400)
.venv/bin/python "$study/submit.py"
if [[ ! -s "$result/finish-job.txt" ]]; then
    ids=$(jq -rs '[.[] | select(.gen == 4 and .stage == "embed") | .job] | if length == 4 then join(":") else error("Incomplete graph") end' "$result/jobs.jsonl")
    cmd=(sbatch --parsable --dependency="afterok:$ids" --kill-on-invalid-dep=yes --chdir="$PWD" --export=ALL,XFEL10572_STUDY=reject388 --job-name=c151-validate --output="$result/%x-%j.log" "$PWD/$study/finish.sh")
    job=$(env -u TMPDIR "${cmd[@]}")
    printf '%s %s\n' "$job" "${cmd[*]}" > "$result/finish-job.txt"
fi
