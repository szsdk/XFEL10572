"""Run SZ-16 full-beamtime far-field candidate expansion, 8-model 3D D5h-UDPR GPU scoring,
and delta unclipped MCMC fitting on newly rescued high-SNR focal-center monomer hits (>22,000 ph)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import emcfile as ef
from mc_spi._records_io import read_record_batch
import numpy as np
import polars as pl

REPO_DIR = Path(__file__).resolve().parents[2]
if str(REPO_DIR / "analysis/representative_3d_reconstruction") not in sys.path:
    sys.path.insert(0, str(REPO_DIR / "analysis/representative_3d_reconstruction"))

from analysis.delay_shape_dynamics.analyze_mcmc_dynamics import load_mcmc_group  # noqa: E402
from analysis.delay_shape_dynamics.submit_mcmc_suite import prepare_and_submit_group  # noqa: E402
from select_highres_dataset import _compute_wide_aperture_features  # noqa: E402
from spb_pipeline.config import DEFAULT_CONFIG, load_config  # noqa: E402
from spb_pipeline.db import open_databases  # noqa: E402
from spb_pipeline.fitting import model_length_to_nm  # noqa: E402


def build_sz16_stage1_candidates(cfg, sample_name: str, out_parquet: Path) -> pl.DataFrame:
    if out_parquet.is_file():
        df = pl.read_parquet(out_parquet)
        print(f"[cached] Loaded {df.height:,} SZ-16 Stage-1 candidates from {out_parquet}", flush=True)
        return df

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
            run_db.select(["run", "sample", "laser_fluence_mj_cm2", "delay_ps"]),
            on="run",
            how="left",
        )
        .sort(["run", "emc_id"])
    )

    _, _, bin4_db = open_databases(cfg)
    det4 = ef.detector(cfg.reconstruction_detector_file)
    feats = _compute_wide_aperture_features(bin4_db, det4, meta)
    all_df = meta.with_columns([pl.Series(k, v) for k, v in feats.items()]).with_columns(
        f_bound=0.25 + 2.2 / pl.col("tot_pair_ph").clip(lower_bound=10.0).sqrt(),
        bg_per_pix=pl.col("bg_far_per_pix"),
        sbr=pl.col("sbr_far"),
    )

    cand = all_df.filter(
        pl.col("ph_r31_250").is_between(650.0, 55000.0)
        & (pl.col("bg_far_per_pix") <= 0.025)
        & (pl.col("sbr_far") >= 10.0)
        & (pl.col("max_core_px") <= 2200.0)
        & (pl.col("friedel_cc") >= 0.78)
        & (pl.col("friedel_asym") <= pl.col("f_bound"))
    ).sort(["run", "emc_id"])

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    cand.write_parquet(out_parquet, compression="zstd", compression_level=3)
    print(
        f"Saved {sample_name} SZ-16 Stage-1 candidates: {cand.height:,} / {meta.height:,} total hits -> {out_parquet}",
        flush=True,
    )
    return cand


def submit_3d_scorer_job(
    repo_dir: Path,
    config_path: Path,
    cand_parquet: Path,
    out_parquet: Path,
    sample_preset: str,
    work_dir: Path,
) -> tuple[str | None, Path]:
    if out_parquet.is_file():
        print(f"  [cached] 3D scored catalog {out_parquet} already exists.", flush=True)
        return None, out_parquet

    work_dir.mkdir(parents=True, exist_ok=True)
    log_fn = work_dir / f"score3d_{sample_preset}.out"
    script_fn = work_dir / f"score3d_{sample_preset}.sh"
    script_fn.write_text(
        f"""#!/usr/bin/env bash
#SBATCH --job-name=sz21_3dsc_{sample_preset[:6]}
#SBATCH --partition=allgpu,upex
#SBATCH --constraint="GPU,A100|V100|A6000|P100"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output={log_fn}

set -euo pipefail
cd "{repo_dir}"
source /etc/profile.d/modules.sh
module load maxwell openmpi/5.0.3
export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-4}}
export PYTHONPATH="{repo_dir}:{repo_dir / 'src'}:{repo_dir / 'analysis/representative_3d_reconstruction'}:${{PYTHONPATH:-}}"

"{repo_dir / '.venv/bin/python'}" "{repo_dir / 'analysis/delay_shape_dynamics/score_3d_template_worker.py'}" \\
  "{cand_parquet}" \\
  "{out_parquet}" \\
  --config "{config_path}" \\
  --sample-preset "{sample_preset}" \\
  --qdiv 8
""",
        encoding="utf-8",
    )
    script_fn.chmod(0o755)
    res = subprocess.run(["sbatch", "--parsable", str(script_fn)], check=True, capture_output=True, text=True)
    jid = res.stdout.strip().split(";")[0]
    print(f"  Submitted 8-model 3D GPU scorer ({sample_preset}) -> Slurm {jid}", flush=True)
    return jid, out_parquet


def mark_sz16_monomers(df: pl.DataFrame, sample_tag: str) -> pl.DataFrame:
    """Apply SZ-16 3D Bayesian canonical single-particle gate (unbiased with respect to pump state)."""
    if sample_tag == "bp30_100":
        d_lo, d_hi = 24.5, 35.2
    else:
        d_lo, d_hi = 24.0, 36.2

    # Note: pump-induced bending/melting can lower monomer_fit_resid slightly on ON frames, so use a generous
    # -0.025 floor (calibrated on OFF q06) that rejects multi-particle dimers/aggregates without censoring melted monomers!
    q08_off = float(
        df.filter((~pl.col("pump_laser_on")) & pl.col("D_3d_nm").is_between(d_lo, d_hi))["monomer_fit_resid"].quantile(0.08)
    )
    resid_cut = min(q08_off, -0.015)

    is_mono = (
        pl.col("D_3d_nm").is_between(d_lo, d_hi)
        & (pl.col("vs_byproduct_ll_per_ph") >= 0.008)
        & (pl.col("friedel_cc") >= 0.80)
        & (
            ((pl.col("cz_bin_3d") < 4) & (pl.col("aniso_ll_per_ph") >= 0.028))
            | (
                (pl.col("cz_bin_3d") == 4)
                & (pl.col("aniso_ll_per_ph") >= 0.006)
                & (pl.col("m2_amp") >= 0.18)
                & (pl.col("radial_ringiness") <= 0.54)
                & (pl.col("bessel_min_r_px") >= 58.0)
            )
        )
        & (pl.col("monomer_fit_resid") >= resid_cut)
        & (pl.col("D_5f").is_null() | (pl.col("D_5f") <= (38.0 if sample_tag == "bp30_100" else 34.0)))
    )
    hiq_coh = (
        (pl.col("ph_r250_375") - pl.col("bg_far_per_pix") * 1.28 * 9576.0).clip(lower_bound=0.0)
        + (pl.col("ph_r375_480") - pl.col("bg_far_per_pix") * 1.18 * 10100.0).clip(lower_bound=0.0)
    )
    return df.with_columns(
        hiq_coh_photons=hiq_coh,
        hiq_coh_frac=hiq_coh / pl.col("ph_r31_250").clip(lower_bound=1.0),
        is_sz16_monomer=is_mono,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    t0 = time.monotonic()
    cfg = load_config(args.config)
    config_abs = (REPO_DIR / args.config).resolve() if not args.config.is_absolute() else args.config.resolve()
    base_fit_dir = cfg.fitting_dir / "sz21_delay_dynamics"
    out_dir = REPO_DIR / "analysis/delay_shape_dynamics/outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    cand30 = build_sz16_stage1_candidates(cfg, "Au bipyramids 30-100", base_fit_dir / "bp30_100_sz16_stage1.parquet")
    cand20 = build_sz16_stage1_candidates(cfg, "Au bipyramids 20-70", base_fit_dir / "bp20_70_sz16_stage1.parquet")

    # Find newly rescued Stage-1 frames not yet fitted in yesterday's MCMC catalogs
    old30 = pl.read_parquet(out_dir / "bp30_100_joined_fits.parquet")
    old20 = pl.read_parquet(out_dir / "bp20_70_joined_fits.parquet")
    delta30 = cand30.filter(~pl.col("frame_id").is_in(old30["frame_id"].implode())).sort(["run", "emc_id"])
    delta20 = cand20.filter(~pl.col("frame_id").is_in(old20["frame_id"].implode())).sort(["run", "emc_id"])
    print(f"Newly rescued SZ-16 Stage-1 frames needing MCMC: bp30_100={delta30.height:,}, bp20_70={delta20.height:,}", flush=True)

    all_job_ids: list[str] = []
    mcmc_submitted = []

    scored30_p = out_dir / "bp30_100_sz16_3d_scored.parquet"
    scored20_p = out_dir / "bp20_70_sz16_3d_scored.parquet"
    j_sc30, _ = submit_3d_scorer_job(REPO_DIR, config_abs, base_fit_dir / "bp30_100_sz16_stage1.parquet", scored30_p, "bp30_100", base_fit_dir / "sz16_score3d")
    j_sc20, _ = submit_3d_scorer_job(REPO_DIR, config_abs, base_fit_dir / "bp20_70_sz16_stage1.parquet", scored20_p, "bp20_70", base_fit_dir / "sz16_score3d")
    for j in (j_sc30, j_sc20):
        if j is not None:
            all_job_ids.append(j)

    if delta30.height > 0:
        n_c30 = max(1, min(3, (delta30.height + 1199) // 1200))
        mcmc_submitted += prepare_and_submit_group(
            repo_dir=REPO_DIR, config_path=config_abs, base_dir=base_fit_dir,
            label="bp30_100_sz16_delta_5f", frames=delta30, n_chunks=n_c30,
            model_name="fivefold_unclipped", preset="bp30_100", num_steps=1800, samples_per_step=512,
        )
        mcmc_submitted += prepare_and_submit_group(
            repo_dir=REPO_DIR, config_path=config_abs, base_dir=base_fit_dir,
            label="bp30_100_sz16_delta_def", frames=delta30, n_chunks=n_c30,
            model_name="deformable", preset="bp30_100", num_steps=1400, samples_per_step=512,
        )
    if delta20.height > 0:
        n_c20 = max(1, min(3, (delta20.height + 1199) // 1200))
        mcmc_submitted += prepare_and_submit_group(
            repo_dir=REPO_DIR, config_path=config_abs, base_dir=base_fit_dir,
            label="bp20_70_sz16_delta_5f", frames=delta20, n_chunks=n_c20,
            model_name="fivefold_unclipped", preset="bp20_70", num_steps=1800, samples_per_step=512,
        )
        mcmc_submitted += prepare_and_submit_group(
            repo_dir=REPO_DIR, config_path=config_abs, base_dir=base_fit_dir,
            label="bp20_70_sz16_delta_def", frames=delta20, n_chunks=n_c20,
            model_name="deformable", preset="bp20_70", num_steps=1400, samples_per_step=512,
        )
    all_job_ids.extend([j[0] for j in mcmc_submitted])

    if all_job_ids:
        t_wait = time.time()
        while True:
            res = subprocess.run(["squeue", "-h", "-j", ",".join(all_job_ids), "-o", "%i %T %M"], capture_output=True, text=True)
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if not lines:
                break
            st: dict[str, int] = {}
            for ln in lines:
                s = ln.split()[1]
                st[s] = st.get(s, 0) + 1
            print(f"[{time.time() - t_wait:5.1f}s] Active SZ-16 GPU jobs ({len(lines)}/{len(all_job_ids)}): {st}", flush=True)
            time.sleep(8.0)

    # Verify MCMC delta chunks & merge enriched catalogs
    nm_unit = float(model_length_to_nm(1.0))
    mcmc_cols = [
        "frame_id", "L_5f", "D_5f", "tip_ratio_5f", "bg_5f", "score_5f", "tip_D_5f", "AR_5f", "cz_5f", "phi_xy_5f",
        "L_def", "D_def", "end_ratio_def", "profile_power", "bend_fraction", "twist_deg", "abs_twist_deg",
        "corner_trunc", "bg_def", "score_def", "end_D_def", "AR_def", "bend_deg", "abs_bend_deg", "cz_def", "phi_xy_def",
        "dscore_def_5f",
    ]

    summary_stats = {}
    for stag, old_df, delta_h, sc_p in [
        ("bp30_100", old30, delta30.height, scored30_p),
        ("bp20_70", old20, delta20.height, scored20_p),
    ]:
        if not sc_p.is_file():
            raise RuntimeError(f"Missing 3D scored output {sc_p}; check {base_fit_dir / 'sz16_score3d'}/*.out")
        sc_df = pl.read_parquet(sc_p)

        mcmc_base = old_df.select(mcmc_cols)
        if delta_h > 0:
            d5f = load_mcmc_group(base_fit_dir / f"{stag}_sz16_delta_5f", "5f", nm_unit)
            ddef = load_mcmc_group(base_fit_dir / f"{stag}_sz16_delta_def", "def", nm_unit)
            d_join = d5f.join(ddef, on="frame_id", how="inner").with_columns(
                dscore_def_5f=pl.col("score_def") - pl.col("score_5f")
            ).select(mcmc_cols)
            mcmc_all = pl.concat([mcmc_base, d_join], how="vertical_relaxed").unique(subset=["frame_id"], keep="last")
        else:
            mcmc_all = mcmc_base

        enriched = sc_df.join(mcmc_all, on="frame_id", how="left")
        enriched = mark_sz16_monomers(enriched, stag).sort(["run", "emc_id"])
        enr_path = out_dir / f"{stag}_sz16_enriched.parquet"
        enriched.write_parquet(enr_path, compression="zstd", compression_level=3)

        mono = enriched.filter(pl.col("is_sz16_monomer"))
        rescued_bright = mono.filter(pl.col("ph_r31_250") > 22000.0).height
        summary_stats[stag] = {
            "stage1_candidates": int(enriched.height),
            "sz16_verified_monomers": int(mono.height),
            "monomers_on": int(mono.filter(pl.col("pump_laser_on")).height),
            "monomers_off": int(mono.filter(~pl.col("pump_laser_on")).height),
            "rescued_bright_gt_22k_monomers": int(rescued_bright),
            "total_core_photons_M": round(float(mono["ph_r31_250"].sum()) / 1e6, 2),
            "total_hiq_coh_photons_k": round(float(mono["hiq_coh_photons"].sum()) / 1e3, 1),
            "median_friedel_cc": round(float(mono["friedel_cc"].median()), 4),
            "median_sbr_far": round(float(mono["sbr_far"].median()), 1),
            "median_D3d_nm": round(float(mono["D_3d_nm"].median()), 2),
            "iqr_D3d_nm": round(float(mono["D_3d_nm"].quantile(0.75) - mono["D_3d_nm"].quantile(0.25)), 2),
            "corr_cz3d_vs_cz5f": round(
                float(
                    np.corrcoef(
                        mono.filter(pl.col("cz_5f").is_not_null())["cos_theta_z_3d"].to_numpy(),
                        mono.filter(pl.col("cz_5f").is_not_null())["cz_5f"].to_numpy(),
                    )[0, 1]
                ),
                4,
            ),
        }
        print(f"\n[{stag}] SZ-16 Enriched Catalog Summary:", flush=True)
        print(json.dumps(summary_stats[stag], indent=2), flush=True)

    (out_dir / "sz16_catalog_expansion_summary.json").write_text(json.dumps(summary_stats, indent=2), encoding="utf-8")
    print(f"\nCompleted SZ-16 catalog expansion + 3D scoring + delta MCMC in {time.monotonic() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
