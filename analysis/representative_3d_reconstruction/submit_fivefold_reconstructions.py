"""Submit five-fold symmetry NeoEMC 3D reconstructions and wait synchronously."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import time

from spb_pipeline.config import DEFAULT_CONFIG, load_config


# (result_label, source_selection_dir_label, sym_type, sym_burnin_iters, seed)
JOBS = [
    ("sz16_rep1000_ia_to_id5", "sz16_representative_stratified_1000", "ID5", 20, 333),
    ("sz16_half1_ia_to_id5", "sz16_representative_half1_500", "ID5", 20, 101),
    ("sz16_half2_ia_to_id5", "sz16_representative_half2_500", "ID5", 20, 202),
    ("sz16_rep1000_id5_abinitio", "sz16_representative_stratified_1000", "ID5", 0, 333),
    ("sz16_rep1000_ia_to_id5h", "sz16_representative_stratified_1000", "ID5H", 20, 333),
]


def build_sbatch_script(
    repo_dir: Path,
    config_path: Path,
    selection_path: Path,
    out_dir: Path,
    label: str,
    sym_type: str,
    sym_burnin_iters: int,
    seed: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = out_dir / "job.sh"
    log_path = out_dir / "slurm.out"
    content = f"""#!/usr/bin/env bash
#SBATCH --job-name={label[:32]}
#SBATCH --partition=upex,allgpu
#SBATCH --constraint="GPU,A100|V100|P100"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output={log_path}

set -euo pipefail
cd "{repo_dir}"
source /etc/profile.d/modules.sh
module load maxwell openmpi/5.0.3
export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-4}}
export PYTHONPATH="{repo_dir / 'src'}:${{PYTHONPATH:-}}"

"{repo_dir / '.venv/bin/python'}" "{repo_dir / 'analysis/representative_3d_reconstruction/run_neoemc_3d.py'}" \\
  "{selection_path}" \\
  --config "{config_path}" \\
  --label "{label}" \\
  --iterations 60 \\
  --beta-start 0.0005 \\
  --beta-multiplier 1.30 \\
  --beta-interval 3 \\
  --beta-max 0.08 \\
  --quaternion-division 6 \\
  --quaternion-division-improve-interval 9 \\
  --quaternion-division-max 12 \\
  --fluence-update-after 5 \\
  --minimum-detector-radius 31.0 \\
  --maximum-detector-radius 250.0 \\
  --grid-extent 257 \\
  --sym-type {sym_type} \\
  --sym-burnin-iters {sym_burnin_iters} \\
  --seed {seed}
"""
    script_path.write_text(content, encoding="utf-8")
    script_path.chmod(0o755)
    return script_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parents[2]
    config_path = (repo_dir / args.config).resolve() if not args.config.is_absolute() else args.config.resolve()
    cfg = load_config(config_path)
    neo_root = cfg.reconstruction_dir / "neoemc_3d"

    submitted: dict[str, str] = {}
    for label, src_label, sym_type, burnin, seed in JOBS:
        sel_path = neo_root / src_label / "selection.parquet"
        if not sel_path.is_file():
            raise FileNotFoundError(f"Missing selection file: {sel_path}")
        out_dir = neo_root / label
        script = build_sbatch_script(repo_dir, config_path, sel_path, out_dir, label, sym_type, burnin, seed)
        if args.dry_run:
            print(f"[DRY-RUN] Wrote {script}")
            continue
        res = subprocess.run(["sbatch", "--parsable", str(script)], check=True, capture_output=True, text=True)
        job_id = res.stdout.strip().split(";")[0]
        submitted[label] = job_id
        print(f"Submitted {label} ({sym_type}, burnin={burnin}) -> Slurm job {job_id}", flush=True)

    if args.dry_run or not submitted:
        return

    t0 = time.monotonic()
    id_list = ",".join(submitted.values())
    while True:
        sq = subprocess.run(["squeue", "-j", id_list, "-h", "-o", "%i %T %M %R"], capture_output=True, text=True)
        active_lines = [ln.strip() for ln in sq.stdout.splitlines() if ln.strip()]
        if not active_lines:
            break
        print(
            f"[{time.monotonic() - t0:5.0f}s] Active jobs ({len(active_lines)}/{len(submitted)}): "
            + " | ".join(active_lines),
            flush=True,
        )
        time.sleep(10)

    print("\n=== FINAL SLURM JOB STATUS ===")
    sacct = subprocess.run(
        ["sacct", "-j", id_list, "--format=JobID,JobName%28,State,ExitCode,Elapsed,NodeList", "-X"],
        capture_output=True,
        text=True,
    )
    print(sacct.stdout, flush=True)
    for label, job_id in submitted.items():
        h5p = neo_root / label / "reconstruction.h5"
        if not h5p.is_file():
            log_p = neo_root / label / "slurm.out"
            tail = log_p.read_text(encoding="utf-8")[-2000:] if log_p.is_file() else "(no log)"
            raise RuntimeError(f"Job {job_id} ({label}) did not produce {h5p}:\n{tail}")
        print(f"Verified artifact: {h5p} ({h5p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
