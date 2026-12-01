"""Submit 6 parallel wider-q (r=[31, 480], 485^3, q_max=0.274 nm^-1 / d_min=3.65 nm) GPU reconstructions
on the expanded 3,158-pattern single-particle dataset (3 Unassisted ID5 + 3 Phase-Retrieval-Assisted ID5)."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from spb_pipeline.config import DEFAULT_CONFIG, load_config


def write_job_script(
    repo_dir: Path,
    config_path: Path,
    selection_path: Path,
    out_dir: Path,
    label: str,
    rmax: float,
    grid_extent: int,
    pr_assist: bool,
    gpu_constraint: str,
    seed: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = out_dir / "job.sh"
    log_path = out_dir / "slurm.out"
    log_path.unlink(missing_ok=True)
    pr_flags = (
        " \\\n  --pr-assist \\\n  --pr-start-iter 25 \\\n  --pr-interval 5"
        " \\\n  --pr-num-support 1500 \\\n  --pr-strength 0.22"
        if pr_assist
        else ""
    )
    content = f"""#!/usr/bin/env bash
#SBATCH --job-name={label[:32]}
#SBATCH --partition=upex,allgpu
#SBATCH --constraint="{gpu_constraint}"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=01:15:00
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
  --iterations 55 \\
  --beta-start 0.0003 \\
  --beta-multiplier 1.36 \\
  --beta-interval 3 \\
  --beta-max 0.08 \\
  --quaternion-division 7 \\
  --quaternion-division-improve-interval 9 \\
  --quaternion-division-max 12 \\
  --fluence-update-after 5 \\
  --minimum-detector-radius 31.0 \\
  --maximum-detector-radius {rmax} \\
  --grid-extent {grid_extent} \\
  --sym-type ID5 \\
  --sym-burnin-iters 18 \\
  --lock-selection-fluence{pr_flags} \\
  --seed {seed}
"""
    script_path.write_text(content, encoding="utf-8")
    script_path.chmod(0o755)
    return script_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--rmax", type=float, default=480.0)
    parser.add_argument("--grid-extent", type=int, default=485)
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parents[2]
    config_path = (repo_dir / args.config).resolve() if not args.config.is_absolute() else args.config.resolve()
    cfg = load_config(config_path)
    neo_root = cfg.reconstruction_dir / "neoemc_3d"

    specs = [
        # Full 3,158-frame runs pinned to fast V100/A100 32-80GB GPUs
        ("sz16_highres_full_wideq480_ia_to_id5", "sz16_highres_full", False, "GPU,A100|V100", 333),
        ("sz16_highres_half1_wideq480_ia_to_id5", "sz16_highres_half1", False, "GPU,A100|V100|P100", 101),
        ("sz16_highres_half2_wideq480_ia_to_id5", "sz16_highres_half2", False, "GPU,A100|V100|P100", 202),
        ("sz16_highres_full_pr_wideq480_ia_to_id5", "sz16_highres_full", True, "GPU,A100|V100", 333),
        ("sz16_highres_half1_pr_wideq480_ia_to_id5", "sz16_highres_half1", True, "GPU,A100|V100", 101),
        ("sz16_highres_half2_pr_wideq480_ia_to_id5", "sz16_highres_half2", True, "GPU,A100|V100", 202),
    ]

    for label, sel_alias, pr_assist, constraint, seed in specs:
        sel_p = neo_root / sel_alias / "selection.parquet"
        if not sel_p.is_file():
            raise FileNotFoundError(f"Missing selection: {sel_p}")
        script = write_job_script(
            repo_dir, config_path, sel_p, neo_root / label, label,
            args.rmax, args.grid_extent, pr_assist, constraint, seed,
        )
        res = subprocess.run(["sbatch", "--parsable", str(script)], check=True, capture_output=True, text=True)
        jid = res.stdout.strip().split(";")[0]
        print(f"Submitted {label} (pr={pr_assist}, {constraint}) -> {jid}", flush=True)


if __name__ == "__main__":
    main()
