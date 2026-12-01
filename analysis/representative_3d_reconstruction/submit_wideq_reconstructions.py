"""Submit wider-q (r=[31, 450], 461^3 grid, q_max=0.257 nm^-1 / d_min=3.89 nm) ID5 3D reconstructions."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import time

import h5py
import polars as pl

from spb_pipeline.config import DEFAULT_CONFIG, load_config


def build_jobs(tag: str, include_freefl: bool) -> list[tuple[str, str, bool, int]]:
    jobs = [
        (f"sz16_rep1000_{tag}_ia_to_id5", "sz16_rep1000_ia_to_id5", True, 333),
        (f"sz16_half1_{tag}_ia_to_id5", "sz16_half1_ia_to_id5", True, 101),
        (f"sz16_half2_{tag}_ia_to_id5", "sz16_half2_ia_to_id5", True, 202),
    ]
    if include_freefl:
        jobs.append((f"sz16_rep1000_{tag}_freefl_ia_to_id5", "sz16_rep1000_ia_to_id5", False, 333))
    return jobs


def prepare_core_fluence_selection(core_h5: Path, dst_parquet: Path) -> Path:
    with h5py.File(core_h5, "r") as fh:
        fids = fh["frame_id"][:]
        fl = fh["fluence_final"][:]
    dst_parquet.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "hit_id": pl.Series(fids, dtype=pl.UInt64),
        "fluence_scale": pl.Series(fl, dtype=pl.Float64),
    }).write_parquet(dst_parquet, compression="zstd", compression_level=3)
    return dst_parquet


def build_sbatch_script(
    repo_dir: Path,
    config_path: Path,
    selection_path: Path,
    out_dir: Path,
    label: str,
    rmax: float,
    grid_extent: int,
    qdiv_max: int,
    qdiv_interval: int,
    lock_fluence: bool,
    pr_assist: bool,
    pr_num_support: int,
    pr_strength: float,
    seed: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = out_dir / "job.sh"
    log_path = out_dir / "slurm.out"
    lock_flag = " \\\n  --lock-selection-fluence" if lock_fluence else ""
    pr_flag = (
        f" \\\n  --pr-assist \\\n  --pr-start-iter 25 \\\n  --pr-interval 5"
        f" \\\n  --pr-num-support {pr_num_support} \\\n  --pr-strength {pr_strength}"
        if pr_assist
        else ""
    )
    content = f"""#!/usr/bin/env bash
#SBATCH --job-name={label[:32]}
#SBATCH --partition=upex,allgpu
#SBATCH --constraint="GPU,A100|V100|P100"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:50:00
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
  --quaternion-division-improve-interval {qdiv_interval} \\
  --quaternion-division-max {qdiv_max} \\
  --fluence-update-after 5 \\
  --minimum-detector-radius 31.0 \\
  --maximum-detector-radius {rmax} \\
  --grid-extent {grid_extent} \\
  --sym-type ID5 \\
  --sym-burnin-iters 20{lock_flag}{pr_flag} \\
  --seed {seed}
"""
    script_path.write_text(content, encoding="utf-8")
    script_path.chmod(0o755)
    return script_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--rmax", type=float, default=450.0)
    parser.add_argument("--grid-extent", type=int, default=461)
    parser.add_argument("--qdiv-max", type=int, default=13)
    parser.add_argument("--qdiv-interval", type=int, default=8)
    parser.add_argument("--tag", type=str, default="wideq450")
    parser.add_argument("--skip-freefl", action="store_true")
    parser.add_argument("--pr-assist", action="store_true")
    parser.add_argument("--pr-num-support", type=int, default=1500)
    parser.add_argument("--pr-strength", type=float, default=0.22)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parents[2]
    config_path = (repo_dir / args.config).resolve() if not args.config.is_absolute() else args.config.resolve()
    cfg = load_config(config_path)
    neo_root = cfg.reconstruction_dir / "neoemc_3d"

    submitted: dict[str, str] = {}
    for label, core_label, lock_fl, seed in build_jobs(args.tag, not args.skip_freefl):
        core_h5 = neo_root / core_label / "reconstruction.h5"
        if not core_h5.is_file():
            raise FileNotFoundError(f"Missing core H5 for fluence/selection: {core_h5}")
        out_dir = neo_root / label
        sel_path = prepare_core_fluence_selection(core_h5, out_dir / "selection.parquet")
        script = build_sbatch_script(
            repo_dir, config_path, sel_path, out_dir, label,
            args.rmax, args.grid_extent, args.qdiv_max, args.qdiv_interval, lock_fl,
            args.pr_assist, args.pr_num_support, args.pr_strength, seed,
        )
        if args.dry_run:
            print(f"[DRY-RUN] Wrote {script}")
            continue
        res = subprocess.run(["sbatch", "--parsable", str(script)], check=True, capture_output=True, text=True)
        job_id = res.stdout.strip().split(";")[0]
        submitted[label] = job_id
        print(
            f"Submitted {label} (r=[31,{args.rmax}], ext={args.grid_extent}, lock_fluence={lock_fl}) -> Slurm job {job_id}",
            flush=True,
        )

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

    print("\n=== FINAL WIDE-Q SLURM JOB STATUS ===")
    sacct = subprocess.run(
        ["sacct", "-j", id_list, "--format=JobID,JobName%32,State,ExitCode,Elapsed,NodeList", "-X"],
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
