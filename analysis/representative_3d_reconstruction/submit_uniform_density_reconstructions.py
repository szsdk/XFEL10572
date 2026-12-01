"""Submit 3 parallel Uniform-Density Phase-Retrieval-Assisted wider-q (r=[31, 480], 483^3, d_min=3.66 nm)
GPU NeoEMC reconstructions (Full N=3,158 + Disjoint Gold-Standard Split Halves Half-1 & Half-2)."""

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
    shrinkwrap_sigma: float,
    gpu_constraint: str,
    seed: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = out_dir / "job.sh"
    log_path = out_dir / "slurm.out"
    log_path.unlink(missing_ok=True)
    content = f"""#!/usr/bin/env bash
#SBATCH --job-name={label[:32]}
#SBATCH --partition=allgpu,upex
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
  --lock-selection-fluence \\
  --pr-assist \\
  --pr-start-iter 25 \\
  --pr-interval 5 \\
  --pr-num-support 1400 \\
  --pr-dm-steps 60 \\
  --pr-er-steps 40 \\
  --pr-strength 0.22 \\
  --pr-outer-boost 0.10 \\
  --pr-shrinkwrap-sigma {shrinkwrap_sigma} \\
  --pr-uniform-density \\
  --pr-uniform-band 0.10 \\
  --pr-uniform-pull 0.75 \\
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
    parser.add_argument("--tag", type=str, default="d5h_udpr_wideq480")
    parser.add_argument("--shrinkwrap-sigma", type=float, default=0.68)
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parents[2]
    config_path = (repo_dir / args.config).resolve() if not args.config.is_absolute() else args.config.resolve()
    cfg = load_config(config_path)
    neo_root = cfg.reconstruction_dir / "neoemc_3d"
    sel_dir = Path(__file__).resolve().parent / "outputs"

    specs = [
        (f"sz16_highres_full_{args.tag}_ia_to_id5", "sz16_highres_full.parquet", "GPU,A6000|V100-SXM2-32GB|A100|V100", 333),
        (f"sz16_highres_half1_{args.tag}_ia_to_id5", "sz16_highres_half1.parquet", "GPU,A6000|V100-SXM2-32GB|A100|V100", 101),
        (f"sz16_highres_half2_{args.tag}_ia_to_id5", "sz16_highres_half2.parquet", "GPU,A6000|V100-SXM2-32GB|A100|V100", 202),
    ]

    for label, sel_file, constraint, seed in specs:
        sel_path = sel_dir / sel_file
        if not sel_path.is_file():
            raise FileNotFoundError(f"Missing selection parquet: {sel_path}")
        out_dir = neo_root / label
        job_sh = write_job_script(
            repo_dir,
            config_path,
            sel_path,
            out_dir,
            label,
            args.rmax,
            args.grid_extent,
            args.shrinkwrap_sigma,
            constraint,
            seed,
        )
        res = subprocess.run(["sbatch", str(job_sh)], check=True, capture_output=True, text=True)
        print(f"{label}: {res.stdout.strip()}", flush=True)


if __name__ == "__main__":
    main()
