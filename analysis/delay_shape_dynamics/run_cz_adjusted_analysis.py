"""Orientation-deconfounded within-run estimator + pooled & fluence-stratified delay curves."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.stats import f as f_dist, spearmanr, ttest_1samp

out_dir = Path("analysis/delay_shape_dynamics/outputs")


def cz_adjusted_within_run_effects(
    df: pl.DataFrame,
    params: list[str],
    *,
    avoid_mod4_runs: set[int] | None = None,
    cz_max: float = 0.78,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Within each run, remove linear + quadratic dependence on cz_5f and log10(ph) via OLS,
    then compute exact ON - OFF mean & median residual shifts AND OFF1 - OFF2 placebo shifts!

    This eliminates random orientation / brightness sampling noise between ON and OFF pulses
    inside small per-run subsets while retaining 2x more frames than a hard cz < 0.65 cut!
    """
    avoid_mod4_runs = avoid_mod4_runs or set()
    sub = df.filter(pl.col("cz_5f") <= cz_max).clone()

    cz = sub["cz_5f"].to_numpy()
    lph = np.log10(np.maximum(sub["ph_r31_250"].to_numpy(), 1.0))
    X = np.column_stack([np.ones(len(cz)), cz - cz.mean(), (cz - cz.mean()) ** 2, lph - lph.mean()])

    adj_cols = []
    for p in params:
        y = sub[p].to_numpy().astype(np.float64)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        # Keep grand mean beta[0], subtract only orientation & brightness covariate deviations!
        y_adj = y - (X[:, 1:] @ beta[1:])
        adj_cols.append(pl.Series(f"{p}_adj", y_adj))
    sub = sub.with_columns(adj_cols)

    work = sub.filter((~pl.col("run").is_in(list(avoid_mod4_runs))) | (pl.col("mod12") != 4))
    aggs = [pl.len().alias("n")]
    for p in params:
        aggs.append(pl.col(f"{p}_adj").mean().alias(f"{p}_mean"))
        aggs.append(pl.col(f"{p}_adj").median().alias(f"{p}_med"))

    rs = work.group_by(["run", "laser_fluence_mj_cm2", "delay_ps", "pump_laser_scheme", "pump_laser_on"]).agg(aggs)
    paired = rs.filter(pl.col("pump_laser_on") & (pl.col("n") >= 6)).join(
        rs.filter((~pl.col("pump_laser_on")) & (pl.col("n") >= 6)),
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
    placebo = rs_n.filter((pl.col("mod12") == 4) & (pl.col("n") >= 5)).join(
        rs_n.filter((pl.col("mod12") == 8) & (pl.col("n") >= 5)),
        on=["run", "laser_fluence_mj_cm2", "delay_ps"],
        suffix="_off",
    )
    if placebo.height > 0:
        placebo = placebo.with_columns(d_exprs).sort(["laser_fluence_mj_cm2", "delay_ps", "run"])
    return paired, placebo


def harmonic_scan(t: np.ndarray, y: np.ndarray, max_d: float = 50.0):
    m = t <= max_d
    ts, ys = t[m], y[m]
    n = len(ts)
    ss_tot = float(np.sum((ys - ys.mean()) ** 2)) + 1e-15
    best = (1.0, np.nan, np.nan, 0.0)
    for T in np.linspace(7.0, 60.0, 107):
        X = np.column_stack([np.ones(n), np.cos(2 * np.pi * ts / T), np.sin(2 * np.pi * ts / T)])
        b, *_ = np.linalg.lstsq(X, ys, rcond=None)
        ss_res = float(np.sum((ys - X @ b) ** 2))
        f_st = ((ss_tot - ss_res) / 2.0) / (ss_res / max(n - 3, 1) + 1e-15)
        pv = float(f_dist.sf(f_st, 2, n - 3))
        if pv < best[0]:
            best = (pv, float(T), float(np.hypot(b[1], b[2])), 1.0 - ss_res / ss_tot)
    return best


def main() -> None:
    params = [
        "L_5f", "D_5f", "tip_ratio_5f", "tip_D_5f", "AR_5f",
        "L_def", "D_def", "end_ratio_def", "end_D_def", "AR_def",
        "profile_power", "abs_bend_deg", "abs_twist_deg", "corner_trunc", "dscore_def_5f",
    ]

    for stag, d_cut, avoid in [
        ("bp30_100", 38.0, set()),
        ("bp20_70", 30.0, set(range(45, 68))),
    ]:
        df = pl.read_parquet(out_dir / f"{stag}_joined_fits.parquet").filter(pl.col("D_5f") < d_cut)
        paired, placebo = cz_adjusted_within_run_effects(df, params, avoid_mod4_runs=avoid, cz_max=0.78)
        paired.write_csv(out_dir / f"{stag}_cz_adjusted_within_run.csv")
        if placebo.height > 0:
            placebo.write_csv(out_dir / f"{stag}_cz_adjusted_placebo.csv")

        print(f"\n================ CZ-ADJUSTED ANALYSIS: {stag} (runs={paired.height}) ================")
        # 1. Pooled low-moderate fluence (5, 10, 20 mJ/cm^2) -> 6-7 runs per delay!
        low_mod = paired.filter(pl.col("laser_fluence_mj_cm2").is_in([5.0, 10.0, 20.0])).sort("delay_ps")
        t_lm = low_mod["delay_ps"].to_numpy()
        print(f"  [Pooled 5-20 mJ/cm2: {low_mod.height} runs across 16 delays]")
        for p in params:
            for s in ("mean", "med"):
                col = f"d_{p}_{s}"
                v = low_mod[col].to_numpy()
                tp = ttest_1samp(v, 0.0).pvalue
                rho, sp = spearmanr(t_lm, v)
                late = v[t_lm >= 15.0]
                lp = ttest_1samp(late, 0.0).pvalue
                pv_osc, T_osc, amp_osc, r2_osc = harmonic_scan(t_lm, v, 50.0)
                if min(tp, sp, lp, pv_osc) < 0.02:
                    print(
                        f"    {p+'_'+s:22s} | all={v.mean():+.4f}(p={tp:.3g}) | "
                        f"rho={rho:+.3f}(p={sp:.3g}) | >=15ps={late.mean():+.4f}(p={lp:.3g}) | "
                        f"osc T={T_osc:4.1f}ps amp={amp_osc:.4f} (p={pv_osc:.3g})"
                    )

        # 2. Per-fluence highlights on cz-adjusted estimator
        print(f"  [Per-fluence highlights ({stag})]")
        for fl in sorted(paired["laser_fluence_mj_cm2"].unique().to_list()):
            pf = paired.filter(pl.col("laser_fluence_mj_cm2") == fl).sort("delay_ps")
            if pf.height < 5:
                continue
            tf = pf["delay_ps"].to_numpy()
            pf_n = placebo.filter(pl.col("laser_fluence_mj_cm2") == fl).sort("delay_ps") if placebo.height > 0 else None
            for p in params:
                for s in ("mean", "med"):
                    col = f"d_{p}_{s}"
                    v = pf[col].to_numpy()
                    tp = ttest_1samp(v, 0.0).pvalue
                    rho, sp = spearmanr(tf, v)
                    late = v[tf >= 15.0]
                    lp = ttest_1samp(late, 0.0).pvalue if len(late) >= 4 else 1.0
                    pv_osc, T_osc, amp_osc, _ = harmonic_scan(tf, v, 50.0)
                    if min(tp, sp, lp, pv_osc) < 0.012:
                        np_str = "n/a"
                        if pf_n is not None and pf_n.height >= 5:
                            nv = pf_n[col].to_numpy()
                            np_str = f"{ttest_1samp(nv,0).pvalue:.2g}/{spearmanr(pf_n['delay_ps'].to_numpy(),nv)[1]:.2g}"
                        print(
                            f"    F={fl:5.1f} | {p+'_'+s:20s} | all={v.mean():+.4f}(p={tp:.3g}) | "
                            f"rho={rho:+.3f}(p={sp:.3g}) | >=15ps={late.mean() if len(late) else np.nan:+.4f}(p={lp:.3g}) | "
                            f"osc T={T_osc:4.1f}ps(p={pv_osc:.3g}) | [null {np_str}]"
                        )


if __name__ == "__main__":
    main()
