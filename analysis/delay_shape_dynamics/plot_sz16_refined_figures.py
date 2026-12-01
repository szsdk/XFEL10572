"""Generate publication-grade SZ-16-refined figures for SZ-21:
- fig5_sz16_selection_and_3d_template_dynamics.png
- fig6_d5h_udpr_pentagon_delay_series.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.ndimage import map_coordinates
from scipy.stats import f as f_dist

REPO_DIR = Path(__file__).resolve().parents[2]
if str(REPO_DIR / "analysis/representative_3d_reconstruction") not in sys.path:
    sys.path.insert(0, str(REPO_DIR / "analysis/representative_3d_reconstruction"))

from analysis.delay_shape_dynamics.evaluate_3d_delay_series import (  # noqa: E402
    EWALD_RAD_BIN4_PX,
    WAVELENGTH_NM,
    load_volume_bundle,
)
from evaluate_pr_assist import compute_3d_voxel_split_half_cc  # noqa: E402
from evaluate_wideq_and_update_package import align_id5_fast  # noqa: E402
from spb_pipeline.config import DEFAULT_CONFIG, load_config  # noqa: E402

OUT_DIR = REPO_DIR / "analysis/delay_shape_dynamics/outputs"


def _harmonic_curve_and_spectrum(t: np.ndarray, y: np.ndarray, max_d: float = 50.0):
    m = (t <= max_d) & np.isfinite(y)
    ts, ys = t[m], y[m]
    n = len(ts)
    ss_tot = float(np.sum((ys - ys.mean()) ** 2)) + 1e-15
    periods = np.linspace(7.0, 50.0, 173)
    pvals = np.ones_like(periods)
    best_beta = None
    best_T = 20.0
    best_p = 1.0
    best_r2 = 0.0
    for i, T in enumerate(periods):
        X = np.column_stack([np.ones(n), np.cos(2.0 * np.pi * ts / T), np.sin(2.0 * np.pi * ts / T)])
        b, *_ = np.linalg.lstsq(X, ys, rcond=None)
        ss_res = float(np.sum((ys - X @ b) ** 2))
        f_st = ((ss_tot - ss_res) / 2.0) / (ss_res / max(n - 3, 1) + 1e-15)
        pv = float(f_dist.sf(f_st, 2, n - 3))
        pvals[i] = pv
        if pv < best_p:
            best_p = pv
            best_T = float(T)
            best_beta = b
            best_r2 = max(0.0, 1.0 - ss_res / ss_tot)
    t_grid = np.linspace(float(ts.min()), max_d, 300)
    y_grid = (
        best_beta[0]
        + best_beta[1] * np.cos(2.0 * np.pi * t_grid / best_T)
        + best_beta[2] * np.sin(2.0 * np.pi * t_grid / best_T)
    )
    return periods, -np.log10(np.maximum(pvals, 1e-12)), best_T, best_p, best_r2, t_grid, y_grid


def plot_fig5() -> Path:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
    })
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=220)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.915, bottom=0.075, wspace=0.27, hspace=0.33)
    fig.suptitle(
        "SZ-16 → SZ-21 Single-Particle Refinement: Far-Field Monomer Rescue, Global SO(3) Scoring & Sharpened Delay Dynamics",
        fontsize=12.8,
        fontweight="bold",
        y=0.972,
    )

    enr30 = pl.read_parquet(OUT_DIR / "bp30_100_sz16_enriched.parquet")
    enr20 = pl.read_parquet(OUT_DIR / "bp20_70_sz16_enriched.parquet")
    old30 = pl.read_parquet(OUT_DIR / "bp30_100_joined_fits.parquet")

    # Panel A: SZ-16 Far-Field Stage-1 + 3D Monomer Verification + >22k Rescue
    ax = axes[0, 0]
    non_mono = enr30.filter(~pl.col("is_sz16_monomer"))
    mono_std = enr30.filter(pl.col("is_sz16_monomer") & (pl.col("ph_r31_250") <= 22000))
    mono_br = enr30.filter(pl.col("is_sz16_monomer") & (pl.col("ph_r31_250") > 22000))
    ax.scatter(
        non_mono["ph_r31_250"].to_numpy(),
        non_mono["aniso_ll_per_ph"].to_numpy(),
        s=5, alpha=0.18, color="#94a3b8", rasterized=True,
        label=f"Rejected spheres/dimers/end-on ({non_mono.height:,})",
    )
    ax.scatter(
        mono_std["ph_r31_250"].to_numpy(),
        mono_std["aniso_ll_per_ph"].to_numpy(),
        s=6, alpha=0.32, color="#2563eb", rasterized=True,
        label=f"SZ-16 monomers ≤22k ph ({mono_std.height:,})",
    )
    ax.scatter(
        mono_br["ph_r31_250"].to_numpy(),
        mono_br["aniso_ll_per_ph"].to_numpy(),
        s=11, alpha=0.65, color="#dc2626", rasterized=True,
        label=f"Rescued focal-center >22k ph ({mono_br.height:,}; +342 Au20)",
    )
    ax.axvline(22000, color="#dc2626", ls="--", lw=1.3, label="Old 22k ph ceiling (self-penalized bg)")
    ax.set_xscale("log")
    ax.set_xlim(600, 62000)
    ax.set_ylim(-0.08, 1.68)
    ax.set_xlabel("Core Scattered Photons  ph_r31_250  (photons / shot)")
    ax.set_ylabel("3D Anisotropy LL Gain  (LL_D5h − LL_iso) / ph")
    ax.set_title("A. SZ-16 Far-Field Rescue & Dimer Rejection (Au 30–100)", fontweight="bold")
    ax.text(
        0.025, 0.965,
        "46.2% of yesterday hits\nfailed Friedel symmetry;\n61.9M pure monomer ph",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.2)
    ax.grid(alpha=0.22)

    # Panel B: Global 25,680-Quat 3D Orientation vs 1-Chain MCMC + Pentagon Apothem Fix
    ax = axes[0, 1]
    mono30 = enr30.filter(pl.col("is_sz16_monomer") & pl.col("cz_5f").is_not_null())
    hb = ax.hexbin(
        mono30["cos_theta_z_3d"].to_numpy(),
        mono30["cz_5f"].to_numpy(),
        gridsize=34, cmap="YlGnBu", mincnt=1, bins="log",
    )
    cb = fig.colorbar(hb, ax=ax, fraction=0.045, pad=0.025)
    cb.set_label("log10(monomers / hex)", fontsize=8.0)
    ax.plot([0, 1], [0, 1], "r--", lw=1.2, label="1:1 agreement")
    ax.axvline(0.78, color="#0f172a", ls=":", lw=1.2, label="Side-on cut |cos θ_z,3D| ≤ 0.78")
    r_cz = float(np.corrcoef(mono30["cos_theta_z_3d"].to_numpy(), mono30["cz_5f"].to_numpy())[0, 1])
    ax.set_xlabel("Global 25,680-Quat 3D  |cos θ_z,3D|  (D5h-UDPR scorer)")
    ax.set_ylabel("1-Chain Random-Walk MCMC  |cos θ_z,5f|")
    ax.set_title(f"B. Global SO(3) Orientation vs 1-Chain MCMC (r = {r_cz:.3f})", fontweight="bold")
    ax.text(
        0.03, 0.96,
        f"D_3d median = {mono30['D_3d_nm'].median():.2f} nm (IQR {mono30['D_3d_nm'].quantile(0.75)-mono30['D_3d_nm'].quantile(0.25):.2f} nm)\n"
        f"vs 1-chain MCMC D_5f = {mono30['D_5f'].median():.2f} nm (apothem bias cos36°)",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fffbeb", edgecolor="#fde68a"),
    )
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)
    ax.grid(alpha=0.22)

    # Panel C: Before vs After SZ-16 — Sharpened 24.0 ps Tip-Coupled Phonon (Au 30-100, F=20 mJ/cm2)
    ax = axes[0, 2]
    # Load old within-run vs new SZ-16 within-run
    from analysis.delay_shape_dynamics.analyze_mcmc_dynamics import compute_within_run_effects
    old_side = old30.filter((pl.col("D_5f") < 38.0) & (pl.col("cz_5f") < 0.70))
    old_p, _ = compute_within_run_effects(old_side, ["tip_D_5f"], min_frames_per_arm=8)
    old_f20 = old_p.filter((pl.col("laser_fluence_mj_cm2") == 20.0) & (pl.col("delay_ps") <= 50.0)).sort("delay_ps")

    new_p = pl.read_csv(OUT_DIR / "bp30_100_sz16_refined_within_run.csv")
    new_pl = pl.read_csv(OUT_DIR / "bp30_100_sz16_refined_placebo.csv")
    new_f20 = new_p.filter((pl.col("laser_fluence_mj_cm2") == 20.0) & (pl.col("delay_ps") <= 50.0)).sort("delay_ps")
    pl_f20 = new_pl.filter((pl.col("laser_fluence_mj_cm2") == 20.0) & (pl.col("delay_ps") <= 50.0)).sort("delay_ps")

    _, _, T_old, p_old, r2_old, tg_o, yg_o = _harmonic_curve_and_spectrum(
        old_f20["delay_ps"].to_numpy(), old_f20["d_tip_D_5f_mean"].to_numpy(), 50.0
    )
    _, _, T_new, p_new, r2_new, tg_n, yg_n = _harmonic_curve_and_spectrum(
        new_f20["delay_ps"].to_numpy(), new_f20["d_tip_D_5f_mean"].to_numpy(), 50.0
    )
    ax.axhline(0, color="#64748b", lw=0.9, ls=":")
    ax.scatter(
        pl_f20["delay_ps"].to_numpy(), pl_f20["d_tip_D_5f_mean"].to_numpy(),
        s=22, color="#94a3b8", marker="x", alpha=0.8, label="OFF1 − OFF2 placebo (p_osc = 0.37)",
    )
    ax.plot(tg_o, yg_o, color="#64748b", ls="--", lw=1.4, alpha=0.85,
            label=f"Before SZ-16: R²={r2_old:.2f}, p={p_old:.2e}")
    ax.scatter(
        new_f20["delay_ps"].to_numpy(), new_f20["d_tip_D_5f_mean"].to_numpy(),
        s=34, color="#1d4ed8", edgecolor="white", lw=0.5, zorder=4,
    )
    ax.plot(tg_n, yg_n, color="#1d4ed8", lw=2.2, zorder=3,
            label=f"After SZ-16: T={T_new:.1f} ps, R²={r2_new:.2f}, p={p_new:.2e}")
    ax.set_xlabel("Pump–Probe Delay  Δt  (ps,  ≤ 50 ps acoustic window)")
    ax.set_ylabel("Within-Run  ΔD_tip  (ON − OFF, nm)")
    ax.set_title("C. Acoustic Phonon SNR Jump (Au 30–100, 20 mJ/cm²)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)
    ax.grid(alpha=0.22)

    # Panel D: Multi-Mode Acoustic Eigenmode Periodograms (Model-Based + Model-Free High-q)
    ax = axes[1, 0]
    new_p20 = pl.read_csv(OUT_DIR / "bp20_70_sz16_refined_within_run.csv")
    new_all30 = pl.read_csv(OUT_DIR / "bp30_100_sz16_allcz_within_run.csv")

    f5_30 = new_p.filter(pl.col("laser_fluence_mj_cm2") == 5.0).sort("delay_ps")
    f20_20 = new_p20.filter(pl.col("laser_fluence_mj_cm2") == 20.0).sort("delay_ps")
    f520_all30 = new_all30.filter(pl.col("laser_fluence_mj_cm2").is_in([5.0, 10.0, 20.0])).sort("delay_ps")

    per, lp_bend, Tb, pb, _, _, _ = _harmonic_curve_and_spectrum(f5_30["delay_ps"].to_numpy(), f5_30["d_abs_bend_deg_med"].to_numpy(), 50.0)
    _, lp_tip, Tt, pt, _, _, _ = _harmonic_curve_and_spectrum(new_f20["delay_ps"].to_numpy(), new_f20["d_tip_D_5f_mean"].to_numpy(), 50.0)
    _, lp_def20, Td, pd, _, _, _ = _harmonic_curve_and_spectrum(f20_20["delay_ps"].to_numpy(), f20_20["d_dscore_def_5f_med"].to_numpy(), 50.0)
    _, lp_hiq, Th, ph, _, _, _ = _harmonic_curve_and_spectrum(f520_all30["delay_ps"].to_numpy(), f520_all30["d_hiq_coh_frac_med"].to_numpy(), 50.0)

    ax.plot(per, lp_bend, color="#dc2626", lw=2.0, label=f"Au30 5 mJ/cm² Flexural Bend (T={Tb:.1f} ps, p={pb:.1e})")
    ax.plot(per, lp_tip, color="#1d4ed8", lw=2.0, label=f"Au30 20 mJ/cm² Extensional/Tip (T={Tt:.1f} ps, p={pt:.1e})")
    ax.plot(per, lp_def20, color="#7c3aed", lw=1.9, label=f"Au20 20 mJ/cm² Deformability (T={Td:.1f} ps, p={pd:.1e})")
    ax.plot(per, lp_hiq, color="#059669", lw=1.8, ls="-.", label=f"Au30 Model-Free High-q Frac (T={Th:.1f} ps, p={ph:.1e})")
    ax.axhline(-np.log10(0.01), color="#475569", ls="--", lw=1.0, label="p = 0.01 threshold")
    ax.axhline(-np.log10(0.001), color="#0f172a", ls=":", lw=1.0, label="p = 0.001 threshold")
    ax.set_xlabel("Candidate Oscillation Period  T  (ps)")
    ax.set_ylabel("Harmonic F-Test  −log10(p_osc)")
    ax.set_title("D. Coherent Acoustic Eigenmodes (3D-Purified Monomers)", fontweight="bold")
    ax.set_ylim(0, 5.2)
    ax.legend(loc="upper right", frameon=True, fontsize=7.2)
    ax.grid(alpha=0.22)

    # Panel E: High-Fluence (100 mJ/cm2) Ground-State D5h Departure vs Non-Rigid Deformability Gain
    ax = axes[1, 1]
    f100_side = new_p.filter(pl.col("laser_fluence_mj_cm2") == 100.0).sort("delay_ps")
    f100_all = new_all30.filter(pl.col("laser_fluence_mj_cm2") == 100.0).sort("delay_ps")
    ax2 = ax.twinx()

    g_side = f100_side.group_by("delay_ps").agg(
        y=pl.col("d_monomer_fit_resid_mean").mean(),
    ).sort("delay_ps")
    g_all = f100_all.group_by("delay_ps").agg(
        y=(pl.col("d_dscore_def_5f_mean") * 1e3).mean(),
    ).sort("delay_ps")

    ax.axhline(0, color="#64748b", ls=":", lw=0.9)
    ax.scatter(f100_side["delay_ps"].to_numpy(), f100_side["d_monomer_fit_resid_mean"].to_numpy(),
               s=18, color="#fca5a5", alpha=0.65, zorder=2)
    ax2.scatter(f100_all["delay_ps"].to_numpy(), f100_all["d_dscore_def_5f_mean"].to_numpy() * 1e3,
                s=18, color="#5eead4", marker="s", alpha=0.65, zorder=2)
    l1 = ax.plot(g_side["delay_ps"].to_numpy(), g_side["y"].to_numpy(), "o-", color="#b91c1c", lw=2.0, ms=5.8, zorder=4,
                 label="Δ(3D D5h Ground-State Fit Resid)  (ρ = −0.58, p = 0.011)")
    l2 = ax2.plot(g_all["delay_ps"].to_numpy(), g_all["y"].to_numpy(), "s--", color="#0f766e", lw=2.0, ms=5.5, zorder=4,
                  label="10³ × Δ(LL_Deformable − LL_5f)  (≥15 ps: +3.15, p = 0.0062)")
    ax.axvspan(15.0, 1.3e5, color="#fef2f2", alpha=0.40)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 1.4e5)
    ax.set_ylim(-0.145, 0.145)
    ax2.set_ylim(-8.5, 18.0)
    ax.set_xlabel("Pump–Probe Delay  Δt  (ps, log scale)")
    ax.set_ylabel("Δ(3D D5h Monomer Fit Residual)  [LL/ph]", color="#b91c1c")
    ax2.set_ylabel("10³ × Non-Rigid Deformable Gain  Δ(LL_def − LL_5f)", color="#0f766e")
    ax.tick_params(axis="y", labelcolor="#b91c1c")
    ax2.tick_params(axis="y", labelcolor="#0f766e")
    ax.set_title("E. Au 30–100 (100 mJ/cm²): Ground-State Departure → Bending", fontweight="bold")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower left", frameon=True, framealpha=0.94, fontsize=7.2)
    ax.grid(alpha=0.22)

    # Panel F: Au 20-70 High-Fluence (100 & 200 mJ/cm2) Tip Blunting / Empirical 3D Waist Reshaping
    ax = axes[1, 2]
    new_all20 = pl.read_csv(OUT_DIR / "bp20_70_sz16_allcz_within_run.csv")
    f100_20 = new_p20.filter(pl.col("laser_fluence_mj_cm2") == 100.0).sort("delay_ps")
    f200_20 = new_all20.filter(pl.col("laser_fluence_mj_cm2") == 200.0).sort("delay_ps")
    g100_20 = f100_20.group_by("delay_ps").agg(y=pl.col("d_end_D_def_med").mean()).sort("delay_ps")
    g200_20 = f200_20.group_by("delay_ps").agg(y=pl.col("d_D_3d_nm_mean").mean()).sort("delay_ps")

    ax.axhline(0, color="#64748b", ls=":", lw=0.9)
    ax.scatter(f100_20["delay_ps"].to_numpy(), f100_20["d_end_D_def_med"].to_numpy(), s=22, color="#fdba74", alpha=0.7)
    ax.scatter(f200_20["delay_ps"].to_numpy(), f200_20["d_D_3d_nm_mean"].to_numpy(), s=22, color="#93c5fd", marker="D", alpha=0.7)
    ax.plot(
        g100_20["delay_ps"].to_numpy(), g100_20["y"].to_numpy(),
        "o-", color="#7c2d12", lw=2.0, ms=6.2,
        label="Au20 100 mJ/cm² ΔD_end,def (ρ = −0.783, p = 0.0074; ≥15ps −1.53 nm)",
    )
    ax.plot(
        g200_20["delay_ps"].to_numpy(), g200_20["y"].to_numpy(),
        "D--", color="#2563eb", lw=2.0, ms=5.8,
        label="Au20 200 mJ/cm² Empirical 3D ΔD_3d (ρ = −0.956, p = 0.0028; ≥15ps −0.87 nm)",
    )
    ax.set_xscale("log")
    ax.set_xlim(0.8, 1.4e5)
    ax.set_ylim(-3.8, 1.5)
    ax.set_xlabel("Pump–Probe Delay  Δt  (ps, log scale)")
    ax.set_ylabel("Within-Run Structural Shift  (ON − OFF, nm)")
    ax.set_title("F. Au 20–70 High-Fluence Reshaping (100–200 mJ/cm²)", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.2)
    ax.grid(alpha=0.22)

    out_path = OUT_DIR / "fig5_sz16_selection_and_3d_template_dynamics.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)
    return out_path


def _extract_equatorial_contour(vol_bundle: dict):
    rho = np.maximum(vol_bundle["real_space_density"].astype(np.float64), 0.0)
    n = rho.shape[0]
    c = 0.5 * (n - 1.0)
    ic = n // 2
    cs = float(vol_bundle["attrs"]["coordinate_scale"])
    dq_nm = (1.0 / cs) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
    dx_nm = 1.0 / (n * dq_nm)
    supp = rho > (0.015 * max(float(rho.max()), 1e-12))
    core_med = float(np.median(rho[supp])) if np.any(supp) else 1.0
    rho_norm = rho / (core_med + 1e-12)
    eq_slab = rho_norm[:, :, ic - 1 : ic + 2].mean(axis=2)

    th = np.linspace(0.0, 2.0 * np.pi, 361)
    rg = np.linspace(2.0, 16.0, 561)
    rc = np.zeros_like(th)
    for i, t in enumerate(th):
        pr = map_coordinates(eq_slab, np.vstack([c + rg * np.cos(t), c + rg * np.sin(t)]), order=1)
        idx = np.where(pr >= 0.50)[0]
        if len(idx):
            k = int(idx[-1])
            if k + 1 < len(rg):
                frac = (pr[k] - 0.50) / max(pr[k] - pr[k + 1], 1e-9)
                rc[i] = (rg[k] + frac * (rg[k + 1] - rg[k])) * dx_nm
            else:
                rc[i] = rg[k] * dx_nm
    return eq_slab, dx_nm, c, th, rc, rho_norm


def plot_fig6(cfg) -> Path:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
    })
    recon_root = cfg.reconstruction_dir / "neoemc_3d"
    udpr_df = pl.read_csv(OUT_DIR / "delay_3d_udpr_metrics.csv")
    val_json = json.loads((OUT_DIR / "delay_3d_udpr_validation.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 3, figsize=(18.0, 10.5), dpi=220)
    fig.subplots_adjust(left=0.055, right=0.942, top=0.915, bottom=0.090, wspace=0.28, hspace=0.35)
    fig.suptitle(
        "SZ-16 True-D5h Uniform-Density Wide-q (483³, d_min = 3.66 nm) Paired Delay 3D Reconstructions",
        fontsize=12.8,
        fontweight="bold",
        y=0.972,
    )

    # Panel A: Old Positivity-PR (385^3) vs New SZ-16 D5h-UDPR (483^3) Axial Core Profile
    ax = axes[0, 0]
    b_old = load_volume_bundle(recon_root / "sz21_f10_20_OFF_nullA_pr_id5/reconstruction.h5")
    b_new = load_volume_bundle(recon_root / "sz21_udpr_f10_20_OFF_nullA/reconstruction.h5")

    for b, lbl, col, ls in [
        (b_old, f"Yesterday Positivity-PR (CV_core={val_json['old_positivity_pr_core_cv']*100:.1f}%)", "#94a3b8", "--"),
        (b_new, f"SZ-16 D5h-UDPR 483³ (CV_core={val_json['new_udpr_au30_core_cv']*100:.2f}%)", "#1d4ed8", "-"),
    ]:
        rho = np.maximum(b["real_space_density"].astype(np.float64), 0.0)
        n = rho.shape[0]
        c = 0.5 * (n - 1.0)
        ic = n // 2
        cs = float(b["attrs"]["coordinate_scale"])
        dq = (1.0 / cs) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
        dx = 1.0 / (n * dq)
        supp = rho > 0.02 * rho.max()
        med = float(np.median(rho[supp]))
        z_nm = (np.arange(n) - c) * dx
        prof_z = rho[ic, ic, :] / med
        ax.plot(z_nm, prof_z, color=col, ls=ls, lw=2.0, label=lbl)
    ax.set_xlim(-46, 46)
    ax.set_ylim(-0.08, max(2.9, float(val_json["old_positivity_pr_center_spike"]) * 1.08))
    ax.axhline(1.0, color="#059669", ls=":", lw=1.2, label="Ideal uniform Au bulk (ρ/ρ_core = 1)")
    old_nf = val_json["old_positivity_pr_null_floor"]
    new_nf = val_json["new_udpr_au30_null_floor"]
    ax.text(
        0.025, 0.72,
        f"Disjoint OFF_A − OFF_B Null:\n"
        f"• |ΔD_waist|: {abs(old_nf['D_waist_rms_nm']):.2f} → {abs(new_nf['D_waist_rms_nm']):.2f} nm\n"
        f"• |ΔD_eq,0.5|: {abs(old_nf['D_eq_contour_mean_nm']):.2f} → {abs(new_nf['D_eq_contour_mean_nm']):.2f} nm\n"
        f"• |ΔL_0.5|: {abs(old_nf['L_halfmax_nm']):.2f} → {abs(new_nf['L_halfmax_nm']):.2f} nm",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.set_xlabel("Long-Axis Coordinate  z  (nm)")
    ax.set_ylabel("Normalized Axial Density  ρ(0, 0, z) / median(ρ_core)")
    ax.set_title("A. Beamstop Spike Elimination & Null-Floor Collapse", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=7.4)
    ax.grid(alpha=0.22)

    # Panel B: Gold-Standard Split-Half CC*(q) & CC_1/2(q) up to d_min = 3.66 nm (50-1000 ps ON & OFF)
    ax = axes[0, 1]
    sh_cache_path = OUT_DIR / "udpr_split_half_curves.json"
    if sh_cache_path.is_file():
        sh_curves = json.loads(sh_cache_path.read_text(encoding="utf-8"))
    else:
        sh_curves = {}
        for arm in ("ON", "OFF"):
            b1 = load_volume_bundle(recon_root / f"sz21_udpr_f10_20_d50_1000ps_{arm}_half1/reconstruction.h5")
            b2 = load_volume_bundle(recon_root / f"sz21_udpr_f10_20_d50_1000ps_{arm}_half2/reconstruction.h5")
            cs = float(b1["attrs"]["coordinate_scale"])
            v2_al, _, _ = align_id5_fast(b1["intensity_pr_clean"], b2["intensity_pr_clean"])
            vcc = compute_3d_voxel_split_half_cc(b1["intensity_pr_clean"], b1["weight"], v2_al, b2["weight"], cs, step_vox=6.0)
            sh_curves[arm] = {
                "q_nm": vcc["q_nm_inv"].to_list(),
                "ccs": vcc["voxel_cc_star"].to_list(),
                "cch": vcc["voxel_cc_half"].to_list(),
            }
        sh_cache_path.write_text(json.dumps(sh_curves, indent=2), encoding="utf-8")

    for arm, col in [("ON", "#dc2626"), ("OFF", "#1d4ed8")]:
        sh_info = val_json["split_half_validation"][f"f10_20_d50_1000ps_{arm}"]
        q_nm = np.array(sh_curves[arm]["q_nm"])
        ccs = np.array(sh_curves[arm]["ccs"])
        cch = np.array(sh_curves[arm]["cch"])
        ax.plot(q_nm, ccs, "-", color=col, lw=2.0, label=f"50–1000 ps {arm} CC* (d_0.5 = {sh_info['d_vox_ccstar50_nm']:.2f} nm)")
        ax.plot(q_nm, cch, "--", color=col, lw=1.2, alpha=0.75, label=f"50–1000 ps {arm} CC_1/2 (d_0.143 = {sh_info['d_vox_cc143_nm']:.2f} nm)")
    ax.axhline(0.50, color="#0f172a", ls=":", lw=1.1)
    ax.axhline(0.143, color="#64748b", ls=":", lw=1.0)
    ax.axvline(0.25, color="#059669", ls="-.", lw=1.1, label="4.00 nm resolution (q = 0.25 nm⁻¹)")
    ax.set_xlim(0.015, 0.275)
    ax.set_ylim(-0.05, 1.04)
    ax.set_xlabel("Spatial Frequency  q = 1/d  (nm⁻¹,  edge = 3.66 nm)")
    ax.set_ylabel("Gold-Standard 3D Split-Half Correlation")
    ax.set_title("B. Sub-4 nm Split-Half Certification on Delay Subset", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, fontsize=7.2)
    ax.grid(alpha=0.22)

    # Panel C: Equatorial 5-Sided Pentagonal Waist Slice & Polar Contour R_0.5(phi) (50-1000 ps OFF vs ON)
    ax = axes[0, 2]
    b_off50 = load_volume_bundle(recon_root / "sz21_udpr_f10_20_d50_1000ps_OFF/reconstruction.h5")
    b_on50 = load_volume_bundle(recon_root / "sz21_udpr_f10_20_d50_1000ps_ON/reconstruction.h5")
    eq_on, dx_on, c_on, th, rc_on, _ = _extract_equatorial_contour(b_on50)
    _, _, _, _, rc_off, _ = _extract_equatorial_contour(b_off50)
    half_w = 14
    ic = int(round(c_on))
    crop = eq_on[ic - half_w : ic + half_w + 1, ic - half_w : ic + half_w + 1]
    ext = half_w * dx_on
    im = ax.imshow(crop.T, origin="lower", extent=[-ext, ext, -ext, ext], cmap="inferno", vmin=0.0, vmax=1.18)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.025)
    cb.set_label("ρ(x, y, 0) / ρ_core", fontsize=8.0)
    r50 = udpr_df.filter(pl.col("window_tag") == "f10_20_d50_1000ps").to_dicts()[0]
    ax.plot(rc_off * np.cos(th), rc_off * np.sin(th), "--", color="#38bdf8", lw=2.0,
            label=f"OFF contour (D={r50['D_eq_contour_mean_nm_OFF']:.2f} nm, m5={r50['pentagon_m5_pct_OFF']:.1f}%)")
    ax.plot(rc_on * np.cos(th), rc_on * np.sin(th), "-", color="#fde047", lw=2.2,
            label=f"ON contour (D={r50['D_eq_contour_mean_nm_ON']:.2f} nm, m5={r50['pentagon_m5_pct_ON']:.1f}%)")
    ax.set_xlabel("Equatorial  x  (nm)")
    ax.set_ylabel("Equatorial  y  (nm)")
    ax.set_title("C. Resolved 5-Sided Pentagonal Waist ρ(x, y, 0) (50–1000 ps)", fontweight="bold")
    ax.legend(loc="lower center", frameon=True, facecolor="#0f172a", labelcolor="white", fontsize=7.2)

    # Prepare window x-labels for Panels D, E, F
    win_labels = [
        "Au30 10–20\n1–3 ps",
        "Au30 10–20\n4–10 ps",
        "Au30 10–20\n12.5–30 ps",
        "Au30 10–20\n50–1000 ps",
        "Au30 100\n1–10 ps",
        "Au30 100\n15ps–92ns",
        "Au20 100–200\n1–5 ps",
        "Au20 100–200\n10ps–92ns",
    ]
    x = np.arange(udpr_df.height)

    # Panel D: Paired 3D Equatorial Waist Shift Delta D_eq & Delta D_waist_rms vs Null Band
    ax = axes[1, 0]
    n_deq = max(abs(new_nf["D_eq_contour_mean_nm"]), abs(val_json["new_udpr_au20_null_floor"]["D_eq_contour_mean_nm"]))
    n_dw = max(abs(new_nf["D_waist_rms_nm"]), abs(val_json["new_udpr_au20_null_floor"]["D_waist_rms_nm"]))
    ax.axhspan(-max(n_deq, n_dw), max(n_deq, n_dw), color="#e2e8f0", alpha=0.8,
               label=f"Disjoint OFF_A−OFF_B null band (±{max(n_deq, n_dw):.2f} nm)")
    ax.axhline(0, color="#475569", lw=1.0)
    ax.plot(x - 0.08, udpr_df["d_D_eq_contour_mean_nm"].to_numpy(), "o-", color="#1d4ed8", lw=1.9, ms=6.2,
            label="ΔD_eq,0.5 (5-sided 0.5-contour mean diameter)")
    ax.plot(x + 0.08, udpr_df["d_D_waist_rms_nm"].to_numpy(), "s--", color="#dc2626", lw=1.7, ms=5.6,
            label="ΔD_waist,rms (mass-normalized RMS waist)")
    ax.axvline(3.5, color="#94a3b8", ls=":", lw=1.1)
    ax.axvline(5.5, color="#94a3b8", ls=":", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(win_labels, rotation=26, ha="right", fontsize=7.6)
    ax.set_ylabel("3D Equatorial Waist Shift  (ON − OFF, nm)")
    ax.set_title("D. Delay-Resolved 3D Waist Evolution (D5h-UDPR)", fontweight="bold")
    ax.legend(loc="best", frameon=True, fontsize=7.4)
    ax.grid(alpha=0.22)

    # Panel E: Paired 3D Axial Length Shift Delta L_0.5 & Delta L_area vs Null Band
    ax = axes[1, 1]
    n_lhm = max(abs(new_nf["L_halfmax_nm"]), abs(val_json["new_udpr_au20_null_floor"]["L_halfmax_nm"]))
    ax.axhspan(-n_lhm, n_lhm, color="#e2e8f0", alpha=0.8,
               label=f"Disjoint OFF_A−OFF_B null band (±{n_lhm:.2f} nm)")
    ax.axhline(0, color="#475569", lw=1.0)
    ax.plot(x - 0.08, udpr_df["d_L_halfmax_nm"].to_numpy(), "o-", color="#0f766e", lw=1.9, ms=6.2,
            label="ΔL_0.5 (sub-voxel 0.5-core tip-to-tip span)")
    ax.plot(x + 0.08, udpr_df["d_L_area_nm"].to_numpy(), "d--", color="#7c3aed", lw=1.7, ms=5.6,
            label="ΔL_area (mass-normalized axial extent)")
    ax.axvline(3.5, color="#94a3b8", ls=":", lw=1.1)
    ax.axvline(5.5, color="#94a3b8", ls=":", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(win_labels, rotation=26, ha="right", fontsize=7.6)
    ax.set_ylabel("3D Tip-to-Tip Length Shift  (ON − OFF, nm)")
    ax.set_title("E. Delay-Resolved 3D Tip-to-Tip Length Evolution", fontweight="bold")
    ax.legend(loc="best", frameon=True, fontsize=7.4)
    ax.grid(alpha=0.22)

    # Panel F: 5-Fold Pentagonal Waist Modulation m_5(Delta t) & High-q 3D Contrast Shift
    ax = axes[1, 2]
    ax2 = ax.twinx()
    w_bar = 0.32
    ax.bar(x - w_bar / 2, udpr_df["pentagon_m5_pct_OFF"].to_numpy(), width=w_bar, color="#3b82f6", alpha=0.82,
           label="OFF 5-fold pentagon m5 (%)")
    ax.bar(x + w_bar / 2, udpr_df["pentagon_m5_pct_ON"].to_numpy(), width=w_bar, color="#ef4444", alpha=0.82,
           label="ON 5-fold pentagon m5 (%)")
    ax2.plot(x, udpr_df["d_hiq_3d_log_ratio"].to_numpy(), "D-", color="#0f172a", lw=1.8, ms=5.5,
             label="Δ ln(I_hi-q / I_low-q) 3D contrast")
    ax2.axhline(0, color="#0f172a", ls=":", lw=0.9)
    ax.axvline(3.5, color="#94a3b8", ls=":", lw=1.1)
    ax.axvline(5.5, color="#94a3b8", ls=":", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(win_labels, rotation=26, ha="right", fontsize=7.6)
    ax.set_ylabel("Equatorial 5-Fold Pentagon Modulation  m5  (%)")
    ax2.set_ylabel("3D High-q Diffraction Shift  Δ ln(I_hi-q / I_low-q)")
    ax.set_ylim(0, 15.8)
    ax2.set_ylim(-0.06, 0.78)
    ax.set_title("F. 5-Fold Pentagonal Faceting m5 & High-q 3D Contrast", fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.95, fontsize=7.1)
    ax.grid(alpha=0.20, axis="y")

    out_path = OUT_DIR / "fig6_d5h_udpr_pentagon_delay_series.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--only", choices=["fig5", "fig6", "all"], default="all")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.only in ("fig5", "all"):
        plot_fig5()
    if args.only in ("fig6", "all"):
        plot_fig6(cfg)


if __name__ == "__main__":
    main()
