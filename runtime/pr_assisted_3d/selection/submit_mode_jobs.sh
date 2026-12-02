#!/bin/bash
set -euo pipefail
study=runtime/pr_assisted_3d/selection
root=$(realpath "${1:?Pass the bp30-v2 campaign directory}")
stage=${2:?Pass pilot or refit}
flags=()
case "$stage" in
  pilot)
    array=0-3
    flags+=(--pilot)
    ;;
  refit)
    for stream in A B; do
      for task in 000 001 002 003; do
        test -f "$root/$stream/pilot-$task/receipt.json"
      done
    done
    chunks=$(jq -er '.chunks' "$study/mode_review.json")
    array="0-$((4 * chunks - 1))"
    ;;
  *)
    exit 2
    ;;
esac
ledger="$root/../../allocations.tsv"
mkdir -p "$root/logs"
for stream in A B; do
  job=$(env -u TMPDIR sbatch --parsable --hold -p upex,allgpu \
    -C 'GPUx1&(P100|V100|A100|H200)' -c 4 --mem=12G -t 00:25:00 \
    --array="$array" -J "c154-$stage-$stream" -o "$root/logs/%x-%A_%a.log" \
    "$study/mode_job.sh" "$root" --stream "$stream" "${flags[@]}")
  job=${job%%;*}
  flock "$ledger" bash -c 'printf "%s\t%s\tCNI-154\tjunior-exfl463\tmode-%s-%s\tselection/%s/%s\n" "$1" "$2" "$3" "$4" "$5" "$4" >> "$6"' \
    _ "$job" "$array" "$stage" "$stream" "$(basename "$root")" "$ledger"
  scontrol release "$job"
  printf '%s %s\n' "$stream" "$job"
done
