"""Select clean single-particle pump-probe hits and run parallel GPU unclipped MCMC fits."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
import time

import emcfile as ef
from mc_spi._records_io import read_record_batch
import numpy as np
import polars as pl

from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.db import open_databases


def build_clean_selection(cfg, sample_name: str, out_parquet: Path) -> pl.DataFrame:
    run_db = pl.read_parquet(cfg.run_database_path)
    valid_runs = run_db.filter(
        (pl.col("sample") == sample_name)
        & pl.col("delay_ps").is_not_null()
        & pl.col("laser_fluence_mj_cm2").is_not_null()
        & (~pl.col("comments").fill_null("").str.to_lowercase().str.contains("ignore|no sample|no x-ray"))
    )["run"].to_list()

    parquet_files = [
        str(cfg.metadata_dir / f"r{rn:04d}_proc.parquet")
        for rn in valid_runs
        if (cfg.metadata_dir / f"r{rn:04d}_proc.parquet").exists()
    ]
    meta = (
        pl.scan_parquet(parquet_files)
        .filter(pl.col("is_hit"))
        .select(["run", "emc_id", "frame_id", "train_id", "pulse_id", "pump_laser_on", "pump_laser_scheme"])
        .collect()
        .filter(pl.col("pump_laser_on").is_not_null())
        .with_columns(
            mod12=pl.col("pulse_id") % 12,
            mod8=pl.col("pulse_id") % 8,
        )
        .join(
            run_db.select(["run", "sample", "laser_fluence_mj_cm2", "delay_ps", "comments"]),
            on="run",
            how="left",
        )
        .sort(["run", "emc_id"])
    )

    _, _, bin4_db = open_databases(cfg)
    det4 = ef.detector(cfg.reconstruction_detector_file)
    good = det4.mask == ef.PixelType.GOOD
    r_px = np.linalg.norm(det4.coor, axis=1)
    sig_idx = np.flatnonzero(good & (r_px >= 31.0) & (r_px <= 250.0))
    bg_idx = np.flatnonzero(good & (r_px >= 360.0) & (r_px <= 580.0))

    pats = bin4_db.query(meta.select("frame_id"))
    csr = (pats._get_sparse_ones() + pats._get_sparse_multi()).tocsr()
    ph_coh = np.asarray(csr[:, sig_idx].sum(axis=1)).ravel().astype(np.float64)
    bg_pp = np.asarray(csr[:, bg_idx].sum(axis=1)).ravel().astype(np.float64) / float(len(bg_idx))
    sbr = (ph_coh / float(len(sig_idx))) / (bg_pp + 0.002)

    df = meta.with_columns(
        ph_r31_250=pl.Series(ph_coh),
        bg_per_pix=pl.Series(bg_pp),
        sbr=pl.Series(sbr),
    ).filter(
        (pl.col("ph_r31_250") >= 450.0)
        & (pl.col("ph_r31_250") <= 22000.0)
        & (pl.col("sbr") >= 6.5)
    ).sort(["run", "emc_id"])

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_parquet, compression="zstd", compression_level=3)
    print(
        f"Saved {sample_name}: {df.height:,} clean single-particle hits across "
        f"{df['run'].n_unique()} runs -> {out_parquet}",
        flush=True,
    )
    return df


def prepare_and_submit_group(
    *,
    repo_dir: Path,
    config_path: Path,
    base_dir: Path,
    label: str,
    frames: pl.DataFrame,
    n_chunks: int,
    model_name: str,
    preset: str,
    num_steps: int,
    samples_per_step: int,
) -> list[tuple[str, str, Path, int, int]]:
    wdir = base_dir / label
    chunks_dir = wdir / "chunks"
    out_dir = wdir / "output"
    scripts_dir = wdir / "scripts"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir.mkdir(parents=True, exist_ok=True)

    chunk_size, rem = divmod(frames.height, n_chunks)
    offset = 0
    submitted = []
    expected_samples = num_steps * samples_per_step

    for cid in range(n_chunks):
        sz = chunk_size + (1 if cid < rem else 0)
        sub = frames.slice(offset, sz)
        offset += sz
        chunk_fn = chunks_dir / f"chunk_{cid:04d}.parquet"
        out_fn = out_dir / f"result_{cid:04d}.parquet"
        sub.write_parquet(chunk_fn, compression="zstd", compression_level=3)

        # Skip if already completely evaluated
        if out_fn.exists():
            try:
                rec = read_record_batch(str(out_fn))
                if len(rec.arrays["score_moment0"]) == sz and int(np.min(rec.arrays["score_moment0"])) >= expected_samples:
                    print(f"  [cached] {label} chunk {cid:04d} already complete.", flush=True)
                    continue
            except Exception:
                pass

        job_name = f"{label}_{cid:02d}"[:32]
        log_fn = wdir / f"slurm_{cid:04d}.out"
        script_fn = scripts_dir / f"job_{cid:04d}.sh"
        script_fn.write_text(
            f"""#!/usr/bin/env bash
#SBATCH --job-name={job_name}
#SBATCH --partition=upex,allgpu
#SBATCH --constraint="GPU,A100|V100|P100"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output={log_fn}

set -eo pipefail
source /etc/profile.d/modules.sh
cd "{repo_dir}"
source "{repo_dir / 'source_this'}"
set -u
export PYTHONPATH="{repo_dir}:{repo_dir / 'src'}:${{PYTHONPATH:-}}"

"{repo_dir / '.venv/bin/python'}" "{repo_dir / 'analysis/delay_shape_dynamics/run_mcmc_worker.py'}" \\
  "{chunk_fn}" \\
  "{out_fn}" \\
  --config "{config_path}" \\
  --model "{model_name}" \\
  --preset "{preset}" \\
  --r-min 31.0 \\
  --r-max 250.0 \\
  --num-steps {num_steps} \\
  --samples-per-step {samples_per_step} \\
  --backend gpu
""",
            encoding="utf-8",
        )
        script_fn.chmod(0o755)
        res = subprocess.run(["sbatch", "--parsable", str(script_fn)], check=True, capture_output=True, text=True)
        jid = res.stdout.strip().split(";")[0]
        submitted.append((jid, f"{label}:{cid:04d}", out_fn, sz, expected_samples))
        print(f"  Submitted {label} chunk {cid:04d} ({sz} frames) -> Slurm {jid}", flush=True)
    return submitted


def wait_for_jobs(submitted: list[tuple[str, str, Path, int, int]]) -> None:
    if not submitted:
        print("All chunks already cached and verified.", flush=True)
        return
    job_ids = [j[0] for j in submitted]
    t0 = time.time()
    while True:
        res = subprocess.run(
            ["squeue", "-h", "-j", ",".join(job_ids), "-o", "%i %T %M %R"],
            capture_output=True,
            text=True,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if not lines:
            break
        states: dict[str, int] = {}
        for ln in lines:
            st = ln.split()[1]
            states[st] = states.get(st, 0) + 1
        print(f"[{time.time() - t0:5.1f}s] Active MCMC GPU jobs ({len(lines)}/{len(job_ids)}): {states}", flush=True)
        time.sleep(10.0)

    # Verify all outputs
    failed = []
    for jid, tag, out_fn, sz, expected in submitted:
        if not out_fn.exists():
            failed.append(f"{tag} (job {jid}): missing {out_fn}")
            continue
        rec = read_record_batch(str(out_fn))
        m0 = rec.arrays["score_moment0"]
        if len(m0) != sz or int(np.min(m0)) < expected:
            failed.append(f"{tag} (job {jid}): incomplete rows={len(m0)}/{sz}, min_samples={int(np.min(m0))}/{expected}")
    if failed:
        raise RuntimeError("Some MCMC GPU jobs failed:\n" + "\n".join(failed))
    print(f"All {len(submitted)} MCMC GPU jobs completed and verified in {time.time() - t0:.1f}s!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parents[2]
    cfg = load_config(args.config)
    base_dir = cfg.fitting_dir / "sz21_delay_dynamics"

    sel30_path = base_dir / "bp30_100_clean_single.parquet"
    sel20_path = base_dir / "bp20_70_clean_single.parquet"
    df30 = pl.read_parquet(sel30_path) if sel30_path.exists() else build_clean_selection(cfg, "Au bipyramids 30-100", sel30_path)
    df20 = pl.read_parquet(sel20_path) if sel20_path.exists() else build_clean_selection(cfg, "Au bipyramids 20-70", sel20_path)

    all_jobs = []
    all_jobs += prepare_and_submit_group(
        repo_dir=repo_dir,
        config_path=args.config.resolve(),
        base_dir=base_dir,
        label="bp30_100_fivefold_unclipped",
        frames=df30,
        n_chunks=4,
        model_name="fivefold_unclipped",
        preset="bp30_100",
        num_steps=1800,
        samples_per_step=512,
    )
    all_jobs += prepare_and_submit_group(
        repo_dir=repo_dir,
        config_path=args.config.resolve(),
        base_dir=base_dir,
        label="bp30_100_deformable",
        frames=df30,
        n_chunks=8,
        model_name="deformable",
        preset="bp30_100",
        num_steps=1400,
        samples_per_step=512,
    )
    all_jobs += prepare_and_submit_group(
        repo_dir=repo_dir,
        config_path=args.config.resolve(),
        base_dir=base_dir,
        label="bp20_70_fivefold_unclipped",
        frames=df20,
        n_chunks=3,
        model_name="fivefold_unclipped",
        preset="bp20_70",
        num_steps=1800,
        samples_per_step=512,
    )
    all_jobs += prepare_and_submit_group(
        repo_dir=repo_dir,
        config_path=args.config.resolve(),
        base_dir=base_dir,
        label="bp20_70_deformable",
        frames=df20,
        n_chunks=6,
        model_name="deformable",
        preset="bp20_70",
        num_steps=1400,
        samples_per_step=512,
    )
    wait_for_jobs(all_jobs)


if __name__ == "__main__":
    main()
