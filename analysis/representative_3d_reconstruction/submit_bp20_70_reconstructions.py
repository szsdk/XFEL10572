"""Select full ground-state Au bipyramids 20-70 dataset and submit 3 parallel 483^3 True-D5h UD-PR-ID5
GPU NeoEMC reconstructions (Full + Disjoint Gold-Standard Split Halves Half-1 & Half-2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import polars as pl

from spb_pipeline.config import DEFAULT_CONFIG, load_config


def select_bp20_70_ground_state(repo_dir: Path, out_dir: Path) -> dict:
    df = pl.read_parquet(repo_dir / "analysis/delay_shape_dynamics/outputs/bp20_70_sz16_enriched.parquet")
    # Strictly unpumped ground-state frames in Au bipyramids 20-70:
    # - Exclude runs 73, 74, 113 (Ignore / shutter closed)
    # - In runs 45..67 (where mod12==4 had an X-ray bunch timing offset), keep only mod12==8 strictly unpumped pulses
    off = df.filter(
        pl.col("is_sz16_monomer")
        & (~pl.col("run").is_in([73, 74, 113]))
        & (
            (pl.col("pump_laser_scheme") == "NO LASER")
            | ((pl.col("run") >= 45) & (pl.col("run") <= 67) & (pl.col("mod12") == 8))
            | (((pl.col("run") < 45) | (pl.col("run") > 67)) & (pl.col("pump_laser_on") == False))
        )
    ).with_columns(
        quality_score=(
            pl.col("ph_r31_250").log10()
            + 3.0 * pl.col("monomer_fit_resid")
            + 2.0 * pl.col("aniso_ll_per_ph")
        )
    )

    avail = [off.filter(pl.col("cz_bin_3d") == b).height for b in range(5)]
    # Soft-cap any over-populated polar bin at 1.65x the mean of the other 4 polar quintiles
    # (matching select_highres_dataset.py's soft orientation balancing)
    med_other = float(np.mean(sorted(avail)[:4]))
    cap = int(round(1.65 * med_other))

    parts = []
    chosen_counts = []
    for b in range(5):
        sub = (
            off.filter(pl.col("cz_bin_3d") == b)
            .with_columns(prk=pl.col("quality_score").rank("ordinal", descending=True).over("phi_bin_3d"))
            .sort(["prk", "phi_bin_3d"])
        )
        take = min(sub.height, cap)
        sub_take = sub.head(take)
        chosen_counts.append(int(sub_take.height))
        parts.append(sub_take.drop("prk"))

    sel = (
        pl.concat(parts, how="vertical")
        .sort(["cz_bin_3d", "phi_bin_3d", "run", "ph_r31_250"])
        .with_columns(split_half=(pl.int_range(0, pl.len()) % 2) + 1)
        .sort(["run", "emc_id"])
    )

    fl = sel["fluence_3d"].to_numpy().astype(np.float64)
    fl = np.where(np.isfinite(fl) & (fl > 0), fl, 1.0)
    fl /= fl.mean()
    sel = sel.with_columns(pl.Series("fluence_scale", fl))

    out_dir.mkdir(parents=True, exist_ok=True)
    full_pq = out_dir / "sz16_bp20_70_full.parquet"
    h1_pq = out_dir / "sz16_bp20_70_half1.parquet"
    h2_pq = out_dir / "sz16_bp20_70_half2.parquet"
    meta_pq = out_dir / "sz16_bp20_70_metadata.parquet"

    sel.select(pl.col("frame_id").cast(pl.UInt64), pl.col("fluence_scale")).write_parquet(full_pq, compression="zstd")
    h1 = sel.filter(pl.col("split_half") == 1)
    h2 = sel.filter(pl.col("split_half") == 2)
    h1.select(pl.col("frame_id").cast(pl.UInt64), (pl.col("fluence_scale") / h1["fluence_scale"].mean())).write_parquet(
        h1_pq, compression="zstd"
    )
    h2.select(pl.col("frame_id").cast(pl.UInt64), (pl.col("fluence_scale") / h2["fluence_scale"].mean())).write_parquet(
        h2_pq, compression="zstd"
    )
    sel.write_parquet(meta_pq, compression="zstd")

    summary = {
        "sample": "Au bipyramids 20-70",
        "n_frames_full": int(sel.height),
        "n_frames_half1": int(h1.height),
        "n_frames_half2": int(h2.height),
        "n_runs": int(sel["run"].n_unique()),
        "cz_bin_3d_avail": avail,
        "cz_bin_3d_selected": chosen_counts,
        "core_photons_total": float(sel["ph_r31_250"].sum()),
        "core_photons_median": float(sel["ph_r31_250"].median()),
        "sbr_far_median": float(sel["sbr_far"].median()),
        "friedel_cc_median": float(sel["friedel_cc"].median()),
    }
    (out_dir / "bp20_70_selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Selected Au bipyramids 20-70 ground-state dataset: {summary}", flush=True)
    return summary


def write_job_script(
    repo_dir: Path,
    config_path: Path,
    selection_path: Path,
    out_dir: Path,
    label: str,
    rmax: float,
    grid_extent: int,
    pr_support: int,
    shrinkwrap_sigma: float,
    seed: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = out_dir / "job.sh"
    log_path = out_dir / "slurm.out"
    log_path.unlink(missing_ok=True)
    content = f"""#!/usr/bin/env bash
#SBATCH --job-name={label[:32]}
#SBATCH --partition=upex,allgpu
#SBATCH --constraint="GPU"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=72G
#SBATCH --time=01:15:00
#SBATCH --output={log_path}

set -euo pipefail
cd "{repo_dir}"
source /etc/profile.d/modules.sh
module load maxwell openmpi/5.0.3
export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-4}}
export PYTHONPATH="{repo_dir / 'src'}:{repo_dir / 'analysis/representative_3d_reconstruction'}:${{PYTHONPATH:-}}"

"{repo_dir / '.venv/bin/python'}" "{repo_dir / 'analysis/representative_3d_reconstruction/run_neoemc_3d.py'}" \\
  "{selection_path}" \\
  --config "{config_path}" \\
  --label "{label}" \\
  --iterations 52 \\
  --beta-start 0.00035 \\
  --beta-multiplier 1.37 \\
  --beta-interval 3 \\
  --beta-max 0.08 \\
  --quaternion-division 6 \\
  --quaternion-division-improve-interval 9 \\
  --quaternion-division-max 11 \\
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
  --pr-num-support {pr_support} \\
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
    parser.add_argument("--pr-support", type=int, default=850)
    parser.add_argument("--shrinkwrap-sigma", type=float, default=0.68)
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parents[2]
    config_path = (repo_dir / args.config).resolve() if not args.config.is_absolute() else args.config.resolve()
    cfg = load_config(config_path)
    neo_root = cfg.reconstruction_dir / "neoemc_3d"
    sel_dir = Path(__file__).resolve().parent / "outputs"

    select_bp20_70_ground_state(repo_dir, sel_dir)

    specs = [
        ("sz16_bp20_70_full_d5h_udpr_wideq480_ia_to_id5", "sz16_bp20_70_full.parquet", 333),
        ("sz16_bp20_70_half1_d5h_udpr_wideq480_ia_to_id5", "sz16_bp20_70_half1.parquet", 101),
        ("sz16_bp20_70_half2_d5h_udpr_wideq480_ia_to_id5", "sz16_bp20_70_half2.parquet", 202),
    ]
    for label, sel_name, seed in specs:
        job_sh = write_job_script(
            repo_dir,
            config_path,
            sel_dir / sel_name,
            neo_root / label,
            label,
            args.rmax,
            args.grid_extent,
            args.pr_support,
            args.shrinkwrap_sigma,
            seed,
        )
        res = subprocess.run(["sbatch", str(job_sh)], check=True, capture_output=True, text=True)
        print(f"{label}: {res.stdout.strip()}", flush=True)


if __name__ == "__main__":
    main()
