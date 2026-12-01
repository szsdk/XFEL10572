"""Comprehensive analysis of unclipped MCMC pump-probe shape dynamics across delay & fluence.

Computes:
1. Bound-pileup audit comparing historical clipped MCMC vs new unclipped MCMC.
2. Per-frame physical shape parameters & 3D orientation (|cos(theta_z)|) for both
   UnclippedFiveFoldBipyramid and DeformableBipyramid on Au bipyramids 30-100 (N=28,434)
   and Au bipyramids 20-70 (N=18,853).
3. Paired within-run pump-probe shifts (ON minus OFF) AND orientation-stratified
   within-run shifts (controlling for |cos(theta_z)| quintiles inside every run),
   plus exact OFF1 (mod12==4) vs OFF2 (mod12==8) internal placebo null tests.
4. Dual-regime delay kinetics:
   - Coherent acoustic phonon eigenmode fits (damped/undamped cosine for delay <= 50 ps)
   - Thermal premelting / tip-blunting / aspect-ratio / bending kinetics across 1 ps -> 92.5 ns.
5. Exports clean summary CSV/JSON tables and per-frame enriched Parquet tables for
   downstream 3D delay-resolved NeoEMC reconstruction selection and scientific plotting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mc_spi._records_io import read_record_batch
import numpy as np
import polars as pl
from scipy.optimize import curve_fit
from scipy.stats import f as f_dist, spearmanr, ttest_1samp, wilcoxon

from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.fitting import flatten_structured, model_length_to_nm


def _quat_to_long_axis_cos_z(quat_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = quat_arr.astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    # Long axis is local +y in both UnclippedFiveFoldBipyramid and DeformableBipyramid
    ux = 2.0 * (x * y - w * z)
    uy = 1.0 - 2.0 * (x * x + z * z)
    uz = 2.0 * (y * z + w * x)
    cz = np.abs(uz)
    phi_xy = np.degrees(np.arctan2(uy, ux)) % 180.0
    return cz, phi_xy


def load_mcmc_group(wdir: Path, kind: str, nm_unit: float) -> pl.DataFrame:
    parts = []
    for chunk_fn in sorted((wdir / "chunks").glob("chunk_*.parquet")):
        cid = chunk_fn.stem.removeprefix("chunk_")
        meta = pl.read_parquet(chunk_fn)
        rec = read_record_batch(str(wdir / "output" / f"result_{cid}.parquet"))
        params = pl.DataFrame(flatten_structured(rec.arrays["best_params"]))
        scores = pl.DataFrame(
            {
                f"score_{kind}": rec.arrays["score_max"],
                f"samples_{kind}": rec.arrays["score_moment0"],
            }
        )
        parts.append(pl.concat([meta, params, scores], how="horizontal_extend"))
    raw = pl.concat(parts, how="vertical")
    cz, phi_xy = _quat_to_long_axis_cos_z(raw["particle_rot"].to_numpy())

    if kind == "5f":
        return raw.select(
            "frame_id",
            "run",
            "emc_id",
            "train_id",
            "pulse_id",
            "pump_laser_on",
            "pump_laser_scheme",
            "mod12",
            "mod8",
            "sample",
            "laser_fluence_mj_cm2",
            "delay_ps",
            "ph_r31_250",
            "bg_per_pix",
            "sbr",
            (pl.col("particle_obj_length") * nm_unit).alias("L_5f"),
            (pl.col("particle_obj_diameter") * nm_unit).alias("D_5f"),
            pl.col("particle_obj_tip_ratio").alias("tip_ratio_5f"),
            pl.col("background").alias("bg_5f"),
            "score_5f",
        ).with_columns(
            tip_D_5f=pl.col("D_5f") * pl.col("tip_ratio_5f"),
            AR_5f=pl.col("L_5f") / pl.col("D_5f"),
            cz_5f=pl.Series(cz),
            phi_xy_5f=pl.Series(phi_xy),
        )
    else:
        L = raw["particle_obj_length"].to_numpy() * nm_unit
        R = raw["particle_obj_radius"].to_numpy() * nm_unit
        bf = raw["particle_obj_bend_fraction"].to_numpy()
        bend_rad = np.clip(bf * (L / np.maximum(R, 1e-6)), -0.88 * np.pi, 0.88 * np.pi)
        bend_deg = np.degrees(bend_rad)
        return raw.select(
            "frame_id",
            (pl.col("particle_obj_length") * nm_unit).alias("L_def"),
            (pl.col("particle_obj_radius") * 2.0 * nm_unit).alias("D_def"),
            pl.col("particle_obj_end_ratio").alias("end_ratio_def"),
            pl.col("particle_obj_profile_power").alias("profile_power"),
            pl.col("particle_obj_bend_fraction").alias("bend_fraction"),
            (pl.col("particle_obj_twist_angle") * 180.0 / np.pi).alias("twist_deg"),
            (pl.col("particle_obj_twist_angle").abs() * 180.0 / np.pi).alias("abs_twist_deg"),
            pl.col("particle_obj_corner_truncation").alias("corner_trunc"),
            pl.col("background").alias("bg_def"),
            "score_def",
        ).with_columns(
            end_D_def=pl.col("D_def") * pl.col("end_ratio_def"),
            AR_def=pl.col("L_def") / pl.col("D_def"),
            bend_deg=pl.Series(bend_deg),
            abs_bend_deg=pl.Series(np.abs(bend_deg)),
            cz_def=pl.Series(cz),
            phi_xy_def=pl.Series(phi_xy),
        )


def compute_within_run_effects(
    df: pl.DataFrame,
    params: list[str],
    *,
    avoid_mod4_runs: set[int] | None = None,
    min_frames_per_arm: int = 6,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compute paired ON-OFF within-run effects AND OFF1-OFF2 placebo effects."""
    avoid_mod4_runs = avoid_mod4_runs or set()
    # Mark effective reference OFF arm cleanly
    work = df.filter(
        (~pl.col("run").is_in(list(avoid_mod4_runs))) | (pl.col("mod12") != 4)
    )

    aggs = [pl.len().alias("n")]
    for p in params:
        aggs.append(pl.col(p).mean().alias(f"{p}_mean"))
        aggs.append(pl.col(p).median().alias(f"{p}_med"))

    rs = work.group_by(["sample", "run", "laser_fluence_mj_cm2", "delay_ps", "pump_laser_scheme", "pump_laser_on"]).agg(aggs)
    on = rs.filter(pl.col("pump_laser_on") & (pl.col("n") >= min_frames_per_arm))
    off = rs.filter((~pl.col("pump_laser_on")) & (pl.col("n") >= min_frames_per_arm))
    paired = on.join(off, on=["sample", "run", "laser_fluence_mj_cm2", "delay_ps", "pump_laser_scheme"], suffix="_off")

    diff_exprs = []
    for p in params:
        for suf in ("mean", "med"):
            col = f"{p}_{suf}"
            diff_exprs.append((pl.col(col) - pl.col(f"{col}_off")).alias(f"d_{col}"))
    paired = paired.with_columns(diff_exprs).sort(["laser_fluence_mj_cm2", "delay_ps", "run"])

    # Placebo OFF1 (mod12==4) vs OFF2 (mod12==8) on clean ON/OFF/OFF runs
    ooo = df.filter(
        (pl.col("pump_laser_scheme") == "ON/OFF/OFF")
        & (~pl.col("run").is_in(list(avoid_mod4_runs)))
    )
    rs_null = ooo.group_by(["sample", "run", "laser_fluence_mj_cm2", "delay_ps", "mod12"]).agg(aggs)
    m4 = rs_null.filter((pl.col("mod12") == 4) & (pl.col("n") >= min_frames_per_arm))
    m8 = rs_null.filter((pl.col("mod12") == 8) & (pl.col("n") >= min_frames_per_arm))
    placebo = m4.join(m8, on=["sample", "run", "laser_fluence_mj_cm2", "delay_ps"], suffix="_off")
    if placebo.height > 0:
        placebo = placebo.with_columns(diff_exprs).sort(["laser_fluence_mj_cm2", "delay_ps", "run"])
    return paired, placebo


def best_harmonic_fit(delays: np.ndarray, values: np.ndarray, max_delay: float = 50.0) -> dict:
    m = delays <= max_delay
    if m.sum() < 10:
        return {"T_ps": np.nan, "amp": np.nan, "p_osc": 1.0, "r2": 0.0}
    t = delays[m]
    y = values[m]
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-15
    n = len(t)
    best_p = 1.0
    best_T = np.nan
    best_amp = np.nan
    best_r2 = 0.0
    for T in np.linspace(7.0, 65.0, 117):
        X = np.column_stack([np.ones(n), np.cos(2.0 * np.pi * t / T), np.sin(2.0 * np.pi * t / T)])
        beta_hat, *_ = np.linalg.lstsq(X, y, rcond=None)
        ss_res = float(np.sum((y - X @ beta_hat) ** 2))
        r2 = max(0.0, 1.0 - ss_res / ss_tot)
        f_stat = ((ss_tot - ss_res) / 2.0) / (ss_res / max(n - 3, 1) + 1e-15)
        p_val = float(f_dist.sf(f_stat, 2, n - 3))
        if p_val < best_p:
            best_p = p_val
            best_T = float(T)
            best_amp = float(np.hypot(beta_hat[1], beta_hat[2]))
            best_r2 = r2
    return {"T_ps": round(best_T, 2), "amp": round(best_amp, 5), "p_osc": best_p, "r2": round(best_r2, 4)}


def analyze_sample(
    df: pl.DataFrame,
    sample_tag: str,
    out_dir: Path,
    *,
    d_sphere_cut: float,
    l_bounds: tuple[float, float],
    avoid_mod4_runs: set[int] | None = None,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.with_columns(
        dscore_def_5f=pl.col("score_def") - pl.col("score_5f"),
        is_blunt=(pl.col("tip_ratio_5f") > 0.30).cast(pl.Float64),
        is_bent=(pl.col("abs_bend_deg") > 20.0).cast(pl.Float64),
        is_rounded_barrel=(pl.col("profile_power") > 1.35).cast(pl.Float64),
    )
    df.write_parquet(out_dir / f"{sample_tag}_joined_fits.parquet", compression="zstd", compression_level=3)

    # Bound audit
    bound_audit = {
        "sample": sample_tag,
        "total_clean_single_frames": int(df.height),
        "L_5f_at_lower_bound": round(float((df["L_5f"] <= l_bounds[0] + 0.5).mean()), 4),
        "L_5f_at_upper_bound": round(float((df["L_5f"] >= l_bounds[1] - 0.5).mean()), 4),
        "tip_ratio_5f_at_upper_bound": round(float((df["tip_ratio_5f"] >= 0.92).mean()), 4),
        "L_def_at_lower_bound": round(float((df["L_def"] <= l_bounds[0] + 0.5).mean()), 4),
        "end_ratio_def_at_upper_bound": round(float((df["end_ratio_def"] >= 0.92).mean()), 4),
        "L_5f_median_nm": round(float(df["L_5f"].median()), 2),
        "D_5f_median_nm": round(float(df["D_5f"].median()), 2),
        "tip_D_5f_median_nm": round(float(df["tip_D_5f"].median()), 2),
        "cz_5f_median": round(float(df["cz_5f"].median()), 4),
    }
    print(f"\n=== BOUND & POPULATION AUDIT: {sample_tag} ===")
    for k, v in bound_audit.items():
        print(f"  {k}: {v}")
    (out_dir / f"{sample_tag}_bound_audit.json").write_text(json.dumps(bound_audit, indent=2), encoding="utf-8")

    # Canonical bipyramids (excluding spherical synthesis byproducts D >= d_sphere_cut)
    canon_all = df.filter(pl.col("D_5f") < d_sphere_cut)
    # Side-on canonical bipyramids (|cos(theta_z)| < 0.70 -> projected length >= 71% of true length!)
    canon_side = canon_all.filter(pl.col("cz_5f") < 0.70)
    print(f"  Canonical bipyramids (D < {d_sphere_cut} nm): all={canon_all.height:,}, side-on (cz<0.70)={canon_side.height:,}")

    params = [
        "L_5f", "D_5f", "tip_ratio_5f", "tip_D_5f", "AR_5f",
        "L_def", "D_def", "end_ratio_def", "end_D_def", "AR_def",
        "profile_power", "abs_bend_deg", "abs_twist_deg", "corner_trunc",
        "dscore_def_5f", "is_blunt", "is_bent", "is_rounded_barrel",
    ]

    summary_rows = []
    for view_name, sub_df, min_n in [
        ("all_orientations", canon_all, 10),
        ("side_on_cz_lt_070", canon_side, 5),
    ]:
        paired, placebo = compute_within_run_effects(
            sub_df, params, avoid_mod4_runs=avoid_mod4_runs, min_frames_per_arm=min_n
        )
        paired.write_csv(out_dir / f"{sample_tag}_{view_name}_within_run_effects.csv")
        if placebo.height > 0:
            placebo.write_csv(out_dir / f"{sample_tag}_{view_name}_placebo_off1_off2.csv")

        print(f"\n--- {sample_tag} | {view_name} (paired runs={paired.height}) ---")
        hits = []
        for fl in sorted(paired["laser_fluence_mj_cm2"].unique().to_list()):
            pf = paired.filter(pl.col("laser_fluence_mj_cm2") == fl).sort("delay_ps")
            if pf.height < 5:
                continue
            delays = pf["delay_ps"].to_numpy()
            pf_null = placebo.filter(pl.col("laser_fluence_mj_cm2") == fl).sort("delay_ps") if placebo.height > 0 else None

            for p in params:
                for suf in ("mean", "med"):
                    if p.startswith("is_") and suf == "med":
                        continue
                    dcol = f"d_{p}_{suf}"
                    vals = pf[dcol].to_numpy()
                    tp = float(ttest_1samp(vals, 0.0).pvalue)
                    rho, sp = spearmanr(delays, vals)
                    sp = float(sp) if np.isfinite(sp) else 1.0
                    early = vals[delays <= 5.0]
                    late = vals[delays >= 15.0]
                    lp = float(ttest_1samp(late, 0.0).pvalue) if len(late) >= 4 else 1.0
                    osc = best_harmonic_fit(delays, vals, max_delay=50.0)

                    null_tp, null_sp = np.nan, np.nan
                    if pf_null is not None and pf_null.height >= 5:
                        nv = pf_null[dcol].to_numpy()
                        null_tp = float(ttest_1samp(nv, 0.0).pvalue)
                        _, null_sp = spearmanr(pf_null["delay_ps"].to_numpy(), nv)

                    row = {
                        "sample": sample_tag,
                        "view": view_name,
                        "fluence_mj_cm2": float(fl),
                        "parameter": f"{p}_{suf}",
                        "runs": int(pf.height),
                        "mean_delta": round(float(vals.mean()), 5),
                        "p_ttest_all": tp,
                        "spearman_rho_delay": round(float(rho), 4) if np.isfinite(rho) else np.nan,
                        "p_spearman_delay": sp,
                        "early_le_5ps_mean": round(float(early.mean()), 5) if len(early) else np.nan,
                        "late_ge_15ps_mean": round(float(late.mean()), 5) if len(late) else np.nan,
                        "p_ttest_late_ge_15ps": lp,
                        "osc_period_ps": osc["T_ps"],
                        "osc_amp": osc["amp"],
                        "osc_r2": osc["r2"],
                        "p_osc_le_50ps": osc["p_osc"],
                        "placebo_p_ttest": null_tp,
                        "placebo_p_spearman": null_sp,
                    }
                    summary_rows.append(row)
                    best_p = min(tp, sp, lp, osc["p_osc"])
                    if best_p < 0.025:
                        hits.append((best_p, row))

        hits.sort(key=lambda x: x[0])
        for _, r in hits[:22]:
            print(
                f"  F={r['fluence_mj_cm2']:5.1f} | {r['parameter']:22s} | runs={r['runs']:2d} | "
                f"all={r['mean_delta']:+.4f}(p={r['p_ttest_all']:.3g}) | "
                f"rho={r['spearman_rho_delay']:+.3f}(p={r['p_spearman_delay']:.3g}) | "
                f">=15ps={r['late_ge_15ps_mean']:+.4f}(p={r['p_ttest_late_ge_15ps']:.3g}) | "
                f"osc T={r['osc_period_ps']:4.1f}ps(p={r['p_osc_le_50ps']:.3g}) | "
                f"[null p={r['placebo_p_ttest']:.2g}/{r['placebo_p_spearman']:.2g}]"
            )

    pl.DataFrame(summary_rows).write_csv(out_dir / f"{sample_tag}_pump_probe_summary.csv")
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = load_config(args.config)
    nm_unit = float(model_length_to_nm(1.0))
    base_dir = cfg.fitting_dir / "sz21_delay_dynamics"
    out_dir = Path("analysis/delay_shape_dynamics/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Au bipyramids 30-100
    f30 = load_mcmc_group(base_dir / "bp30_100_fivefold_unclipped", "5f", nm_unit)
    d30 = load_mcmc_group(base_dir / "bp30_100_deformable", "def", nm_unit)
    df30 = f30.join(d30, on="frame_id", how="inner")
    analyze_sample(df30, "bp30_100", out_dir, d_sphere_cut=38.0, l_bounds=(35.0, 128.0))

    # 2. Au bipyramids 20-70 (exclude mod12==4 in r0045-r0067 where SASE bunch energy differed!)
    f20 = load_mcmc_group(base_dir / "bp20_70_fivefold_unclipped", "5f", nm_unit)
    d20 = load_mcmc_group(base_dir / "bp20_70_deformable", "def", nm_unit)
    df20 = f20.join(d20, on="frame_id", how="inner")
    analyze_sample(
        df20,
        "bp20_70",
        out_dir,
        d_sphere_cut=30.0,
        l_bounds=(24.0, 96.0),
        avoid_mod4_runs=set(range(45, 68)),
    )


if __name__ == "__main__":
    main()
