"""Analyze SZ-16-refined pump-probe delay dynamics (3D-verified monomers, global SO(3) orientation
deconfounding, empirical D5h-UDPR 3D template scaling, and far-field-decoupled high-q contrast)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import f as f_dist, spearmanr, ttest_1samp

OUT_DIR = Path("analysis/delay_shape_dynamics/outputs")


def cz3d_adjusted_within_run_effects(
    df: pl.DataFrame,
    params: list[str],
    *,
    avoid_mod4_runs: set[int] | None = None,
    cz_col: str = "cos_theta_z_3d",
    cz_max: float = 0.78,
    min_per_arm: int = 6,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Deconfound against global 3D orientation (cos_theta_z_3d, phi_xy_3d) & brightness, then pair ON - OFF per run."""
    avoid_mod4_runs = avoid_mod4_runs or set()
    sub = df.filter(pl.col(cz_col) <= cz_max).clone()

    cz = sub[cz_col].to_numpy()
    lph = np.log10(np.maximum(sub["ph_r31_250"].to_numpy(), 1.0))
    # Include cos(2*phi_xy) detector central-slit covariate (SZ-16 detector-gap debiasing!)
    phi_rad = np.radians(sub["phi_xy_3d_deg"].to_numpy()) if "phi_xy_3d_deg" in sub.columns else np.zeros_like(cz)
    c2p = np.cos(2.0 * phi_rad)
    X = np.column_stack([
        np.ones(len(cz)),
        cz - cz.mean(),
        (cz - cz.mean()) ** 2,
        lph - lph.mean(),
        c2p - c2p.mean(),
    ])

    adj_cols = []
    for p in params:
        y = sub[p].to_numpy().astype(np.float64)
        valid = np.isfinite(y)
        beta, *_ = np.linalg.lstsq(X[valid], y[valid], rcond=None)
        y_adj = y - (X[:, 1:] @ beta[1:])
        adj_cols.append(pl.Series(f"{p}_adj", y_adj))
    sub = sub.with_columns(adj_cols)

    work = sub.filter((~pl.col("run").is_in(list(avoid_mod4_runs))) | (pl.col("mod12") != 4))
    aggs = [pl.len().alias("n")]
    for p in params:
        aggs.append(pl.col(f"{p}_adj").mean().alias(f"{p}_mean"))
        aggs.append(pl.col(f"{p}_adj").median().alias(f"{p}_med"))

    rs = work.group_by(["run", "laser_fluence_mj_cm2", "delay_ps", "pump_laser_scheme", "pump_laser_on"]).agg(aggs)
    paired = rs.filter(pl.col("pump_laser_on") & (pl.col("n") >= min_per_arm)).join(
        rs.filter((~pl.col("pump_laser_on")) & (pl.col("n") >= min_per_arm)),
        on=["run", "laser_fluence_mj_cm2", "delay_ps", "pump_laser_scheme"],
        suffix="_off",
    )
    d_exprs = [
        (pl.col(f"{p}_{s}") - pl.col(f"{p}_{s}_off")).alias(f"d_{p}_{s}")
        for p in params for s in ("mean", "med")
    ]
    paired = paired.with_columns(d_exprs).sort(["laser_fluence_mj_cm2", "delay_ps", "run"])

    ooo = sub.filter((pl.col("pump_laser_scheme") == "ON/OFF/OFF") & (~pl.col("run").is_in(list(avoid_mod4_runs))))
    rs_n = ooo.group_by(["run", "laser_fluence_mj_cm2", "delay_ps", "mod12"]).agg(aggs)
    placebo = rs_n.filter((pl.col("mod12") == 4) & (pl.col("n") >= max(min_per_arm - 1, 5))).join(
        rs_n.filter((pl.col("mod12") == 8) & (pl.col("n") >= max(min_per_arm - 1, 5))),
        on=["run", "laser_fluence_mj_cm2", "delay_ps"],
        suffix="_off",
    )
    if placebo.height > 0:
        placebo = placebo.with_columns(d_exprs).sort(["laser_fluence_mj_cm2", "delay_ps", "run"])
    return paired, placebo


def harmonic_scan(t: np.ndarray, y: np.ndarray, max_d: float = 50.0) -> tuple[float, float, float, float]:
    m = (t <= max_d) & np.isfinite(y)
    ts, ys = t[m], y[m]
    n = len(ts)
    if n < 10:
        return 1.0, np.nan, np.nan, 0.0
    ss_tot = float(np.sum((ys - ys.mean()) ** 2)) + 1e-15
    best = (1.0, np.nan, np.nan, 0.0)
    for T in np.linspace(7.0, 60.0, 107):
        X = np.column_stack([np.ones(n), np.cos(2.0 * np.pi * ts / T), np.sin(2.0 * np.pi * ts / T)])
        b, *_ = np.linalg.lstsq(X, ys, rcond=None)
        ss_res = float(np.sum((ys - X @ b) ** 2))
        f_st = ((ss_tot - ss_res) / 2.0) / (ss_res / max(n - 3, 1) + 1e-15)
        pv = float(f_dist.sf(f_st, 2, n - 3))
        if pv < best[0]:
            best = (pv, float(T), float(np.hypot(b[1], b[2])), max(0.0, 1.0 - ss_res / ss_tot))
    return best


def summarize_paired_table(
    sample_tag: str,
    paired: pl.DataFrame,
    placebo: pl.DataFrame,
    params: list[str],
) -> list[dict]:
    rows = []
    fluences_groups: list[tuple[str, list[float]]] = [
        ("pooled_5_20", [5.0, 10.0, 20.0]),
        *[(f"{fl:g}", [fl]) for fl in sorted(paired["laser_fluence_mj_cm2"].unique().to_list())],
    ]
    for fl_label, fl_list in fluences_groups:
        sub = paired.filter(pl.col("laser_fluence_mj_cm2").is_in(fl_list)).sort("delay_ps")
        if sub.height < 6:
            continue
        sub_n = placebo.filter(pl.col("laser_fluence_mj_cm2").is_in(fl_list)).sort("delay_ps") if placebo.height > 0 else None
        t = sub["delay_ps"].to_numpy()
        for p in params:
            for s in ("mean", "med"):
                col = f"d_{p}_{s}"
                v = sub[col].to_numpy()
                p_all = float(ttest_1samp(v, 0.0).pvalue)
                rho, p_sp = spearmanr(t, v)
                late = v[t >= 15.0]
                p_late = float(ttest_1samp(late, 0.0).pvalue) if len(late) >= 4 else 1.0
                p_osc, T_osc, amp_osc, r2_osc = harmonic_scan(t, v, 50.0)

                null_pt, null_ps, null_posc = np.nan, np.nan, np.nan
                if sub_n is not None and sub_n.height >= 6:
                    nv = sub_n[col].to_numpy()
                    nt = sub_n["delay_ps"].to_numpy()
                    null_pt = float(ttest_1samp(nv, 0.0).pvalue)
                    null_ps = float(spearmanr(nt, nv)[1])
                    null_posc = harmonic_scan(nt, nv, 50.0)[0]

                rows.append({
                    "sample": sample_tag,
                    "fluence_group": fl_label,
                    "parameter": f"{p}_{s}",
                    "runs": int(sub.height),
                    "mean_delta": round(float(v.mean()), 5),
                    "p_ttest_all": p_all,
                    "spearman_rho": round(float(rho), 4),
                    "p_spearman": float(p_sp),
                    "late_ge_15ps_mean": round(float(late.mean()), 5) if len(late) else np.nan,
                    "p_ttest_late": p_late,
                    "osc_T_ps": round(T_osc, 2) if np.isfinite(T_osc) else np.nan,
                    "osc_amp": round(amp_osc, 5) if np.isfinite(amp_osc) else np.nan,
                    "osc_r2": round(r2_osc, 4),
                    "p_osc_le_50ps": p_osc,
                    "placebo_p_ttest": null_pt,
                    "placebo_p_spearman": null_ps,
                    "placebo_p_osc": null_posc,
                })
    return rows


def main() -> None:
    params = [
        # SZ-16 empirical 3D D5h-UDPR template observables (zero GeomFT mesh assumptions!)
        "L_3d_nm", "D_3d_nm", "AR_3d", "spheroid_ll_gain_per_ph", "monomer_fit_resid", "hiq_coh_frac",
        # Unclipped MCMC observables evaluated on SZ-16-verified monomers + global cos_theta_z_3d
        "L_5f", "D_5f", "tip_ratio_5f", "tip_D_5f", "AR_5f",
        "L_def", "D_def", "end_ratio_def", "end_D_def", "AR_def",
        "profile_power", "abs_bend_deg", "abs_twist_deg", "corner_trunc", "dscore_def_5f",
    ]

    all_summary = []
    for stag, avoid in [
        ("bp30_100", set()),
        ("bp20_70", set(range(45, 68))),
    ]:
        df = pl.read_parquet(OUT_DIR / f"{stag}_sz16_enriched.parquet").filter(
            pl.col("is_sz16_monomer") & pl.col("L_5f").is_not_null()
        )
        paired, placebo = cz3d_adjusted_within_run_effects(
            df, params, avoid_mod4_runs=avoid, cz_col="cos_theta_z_3d", cz_max=0.78, min_per_arm=6
        )
        paired.write_csv(OUT_DIR / f"{stag}_sz16_refined_within_run.csv")
        if placebo.height > 0:
            placebo.write_csv(OUT_DIR / f"{stag}_sz16_refined_placebo.csv")

        # Also evaluate all orientations (cz <= 1.0) specifically for isotropic/radial observables (hiq_coh_frac, D_3d_nm, monomer_fit_resid)
        paired_allcz, placebo_allcz = cz3d_adjusted_within_run_effects(
            df, ["D_3d_nm", "spheroid_ll_gain_per_ph", "monomer_fit_resid", "hiq_coh_frac", "dscore_def_5f"],
            avoid_mod4_runs=avoid, cz_col="cos_theta_z_3d", cz_max=1.0, min_per_arm=8,
        )
        paired_allcz.write_csv(OUT_DIR / f"{stag}_sz16_allcz_within_run.csv")
        if placebo_allcz.height > 0:
            placebo_allcz.write_csv(OUT_DIR / f"{stag}_sz16_allcz_placebo.csv")

        s_rows = summarize_paired_table(stag, paired, placebo, params)
        s_allcz = summarize_paired_table(
            f"{stag}_allcz", paired_allcz, placebo_allcz,
            ["D_3d_nm", "spheroid_ll_gain_per_ph", "monomer_fit_resid", "hiq_coh_frac", "dscore_def_5f"],
        )
        all_summary.extend(s_rows)
        all_summary.extend(s_allcz)

        print(f"\n================ SZ-16 REFINED HIGHLIGHTS: {stag} (paired runs={paired.height}) ================")
        for r in s_rows + s_allcz:
            best_p = min(r["p_ttest_all"], r["p_spearman"], r["p_ttest_late"], r["p_osc_le_50ps"])
            if best_p < 0.008:
                print(
                    f"  [{r['sample']:14s} F={r['fluence_group']:11s}] {r['parameter']:28s} | "
                    f"all={r['mean_delta']:+.5f}(p={r['p_ttest_all']:.3g}) | "
                    f"rho={r['spearman_rho']:+.3f}(p={r['p_spearman']:.3g}) | "
                    f">=15ps={r['late_ge_15ps_mean']:+.5f}(p={r['p_ttest_late']:.3g}) | "
                    f"osc T={r['osc_T_ps']}ps(p={r['p_osc_le_50ps']:.3g}) | "
                    f"[null t={r['placebo_p_ttest']:.2g} sp={r['placebo_p_spearman']:.2g} osc={r['placebo_p_osc']:.2g}]"
                )

    pl.DataFrame(all_summary).write_csv(OUT_DIR / "sz16_refined_pump_probe_summary.csv")
    print(f"\nSaved SZ-16 refined summary -> {OUT_DIR / 'sz16_refined_pump_probe_summary.csv'}")


if __name__ == "__main__":
    main()
