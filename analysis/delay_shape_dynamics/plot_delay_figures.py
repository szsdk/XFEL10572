"""Generate publication-grade scientific figures for SZ-21 delay-dependent shape dynamics."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
from mc_spi._records_io import read_record_batch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec
import numpy as np
import polars as pl
from scipy.ndimage import gaussian_filter
from scipy.stats import f as f_dist, spearmanr, ttest_1samp

from spb_pipeline.config import load_config
from spb_pipeline.fitting import flatten_structured, model_length_to_nm

EWALD_RAD_BIN4_PX = 8500.0
WAVELENGTH_NM = 0.20664032


def _periodogram(t: np.ndarray, y: np.ndarray, periods: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(t)
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-15
    pvals = np.ones_like(periods)
    r2s = np.zeros_like(periods)
    for i, T in enumerate(periods):
        X = np.column_stack([np.ones(n), np.cos(2 * np.pi * t / T), np.sin(2 * np.pi * t / T)])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        ss_res = float(np.sum((y - X @ b) ** 2))
        r2s[i] = max(0.0, 1.0 - ss_res / ss_tot)
        f_st = ((ss_tot - ss_res) / 2.0) / (ss_res / max(n - 3, 1) + 1e-15)
        pvals[i] = max(float(f_dist.sf(f_st, 2, n - 3)), 1e-12)
    return -np.log10(pvals), r2s


def _fit_cos_curve(t: np.ndarray, y: np.ndarray, T: float, t_grid: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(t)), np.cos(2 * np.pi * t / T), np.sin(2 * np.pi * t / T)])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    Xg = np.column_stack([np.ones(len(t_grid)), np.cos(2 * np.pi * t_grid / T), np.sin(2 * np.pi * t_grid / T)])
    return Xg @ b


def plot_fig1_diagnosis_and_unclipped_mcmc(cfg, out_dir: Path) -> Path:
    nm_unit = float(model_length_to_nm(1.0))
    # Load historical clipped generalized & fivefold fits for comparison
    old_gdir = cfg.fitting_dir / "au_bipyramids_selected_generalized_s4"
    old_parts = []
    for ch in sorted((old_gdir / "chunks").glob("chunk_*.parquet")):
        cid = ch.stem.removeprefix("chunk_")
        rec = read_record_batch(str(old_gdir / "output" / f"result_{cid}.parquet"))
        p = pl.DataFrame(flatten_structured(rec.arrays["best_params"]))
        old_parts.append(p)
    old_g = pl.concat(old_parts, how="vertical")
    q = old_g["particle_rot"].to_numpy().astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    old_cz = np.abs(2.0 * (y * z + w * x))
    old_L = old_g["particle_obj_length"].to_numpy() * nm_unit
    old_E = old_g["particle_obj_end_radius"].to_numpy() * 2.0 * nm_unit
    old_D = old_g["particle_obj_radius"].to_numpy() * 2.0 * nm_unit
    old_side = (old_cz < 0.70) & (old_D < 38.0)

    df30 = pl.read_parquet(out_dir / "bp30_100_joined_fits.parquet")
    df20 = pl.read_parquet(out_dir / "bp20_70_joined_fits.parquet")
    new30_side = df30.filter((pl.col("cz_5f") < 0.70) & (pl.col("D_5f") < 38.0))
    new20_side = df20.filter((pl.col("cz_5f") < 0.70) & (pl.col("D_5f") < 30.0))

    fig = plt.figure(figsize=(17.5, 10.2), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig)

    # Panel A: Axial length distribution — Historical Clipped (70 nm wall!) vs Unclipped
    ax = fig.add_subplot(gs[0, 0])
    bins_L = np.linspace(24, 128, 65)
    ax.hist(old_L[old_side], bins=bins_L, density=True, alpha=0.45, color="#d95f02",
            label=f"Prior MCMC (L≥70 nm wall: {(old_L[old_side]<=70.5).mean()*100:.1f}% clipped!)")
    ax.hist(new30_side["L_def"].to_numpy(), bins=bins_L, density=True, histtype="step", lw=2.3, color="#1b9e77",
            label=f"New Unclipped Au 30-100 (med {new30_side['L_def'].median():.1f} nm)")
    ax.hist(new20_side["L_5f"].to_numpy(), bins=bins_L, density=True, histtype="step", lw=2.1, ls="--", color="#2b5c8f",
            label=f"New Unclipped Au 20-70 (med {new20_side['L_5f'].median():.1f} nm)")
    ax.axvline(70.0, color="#d95f02", ls=":", lw=2.0, label="Prior artificial 70 nm lower bound")
    ax.axvline(67.6, color="#111111", ls="-.", lw=1.6, label="SZ-16 3D ModePhaser length (67.6 nm)")
    ax.set_xlabel("Side-on fitted bipyramid length L (nm)", fontsize=10)
    ax.set_ylabel("Probability density", fontsize=10)
    ax.set_title("A. Elimination of 70 nm Length Wall\n(Side-On Canonical Bipyramids, |cos θ_z| < 0.70)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, frameon=True, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel B: Tip diameter / tip-ratio ceiling removal
    ax = fig.add_subplot(gs[0, 1])
    bins_T = np.linspace(0, 26, 55)
    ax.hist(old_E[old_D < 38.0], bins=bins_T, density=True, alpha=0.45, color="#d95f02",
            label=f"Prior MCMC (D_tip≤12 nm wall: {(old_E>=11.8).mean()*100:.1f}% clipped!)")
    ax.hist(new30_side["end_D_def"].to_numpy(), bins=bins_T, density=True, histtype="step", lw=2.3, color="#1b9e77",
            label=f"New Unclipped Au 30-100 (0.01% clipped)")
    ax.hist(new20_side["end_D_def"].to_numpy(), bins=bins_T, density=True, histtype="step", lw=2.1, ls="--", color="#2b5c8f",
            label=f"New Unclipped Au 20-70 (0.04% clipped)")
    ax.axvline(12.0, color="#d95f02", ls=":", lw=2.0, label="Prior artificial 12 nm ceiling")
    ax.set_xlabel("Flat-end / tip diameter D_tip (nm)", fontsize=10)
    ax.set_ylabel("Probability density", fontsize=10)
    ax.set_title("B. Elimination of 12 nm Tip-Truncation Ceiling\n(Dimensionless Ratio D_tip / D_eq ∈ [0.02, 0.94])", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, frameon=True, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: Orientation bias correction from r=[31, 250] coherent pixel window
    ax = fig.add_subplot(gs[0, 2])
    bins_cz = np.linspace(0, 1, 26)
    ax.hist(old_cz, bins=bins_cz, density=True, alpha=0.45, color="#d95f02",
            label=f"Prior 55,367-px fit (med |cos θ_z| = {np.median(old_cz):.3f})")
    ax.hist(df30["cz_5f"].to_numpy(), bins=bins_cz, density=True, histtype="step", lw=2.3, color="#1b9e77",
            label=f"Coherent r=[31,250] Au 30-100 (med = {df30['cz_5f'].median():.3f})")
    ax.hist(df20["cz_5f"].to_numpy(), bins=bins_cz, density=True, histtype="step", lw=2.1, ls="--", color="#2b5c8f",
            label=f"Coherent r=[31,250] Au 20-70 (med = {df20['cz_5f'].median():.3f})")
    ax.axhline(1.0, color="0.35", ls=":", lw=1.4, label="Isotropic 3D S² uniform (= 1.0)")
    ax.axvspan(0.0, 0.70, color="#1b9e77", alpha=0.08, label="Side-on axial-sensitive zone (< 0.70)")
    ax.set_xlabel("Polar orientation |cos θ_z| relative to X-ray beam", fontsize=10)
    ax.set_ylabel("Probability density", fontsize=10)
    ax.set_title("C. Suppression of Carrier-Gas End-On Bias\n(7,518 Coherent Pixels vs 47,849 Gas Pixels)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, frameon=True, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel D: Instrumental pulse-by-pulse baseline & SASE audit
    ax = fig.add_subplot(gs[1, 0])
    p30_adj = pl.read_csv(out_dir / "bp30_100_cz_adjusted_within_run.csv")
    n30_adj = pl.read_csv(out_dir / "bp30_100_cz_adjusted_placebo.csv")
    lm30 = p30_adj.filter(pl.col("laser_fluence_mj_cm2").is_in([5.0, 10.0, 20.0]))
    vals_on_off = lm30["d_dscore_def_5f_med"].to_numpy() * 1e3
    vals_null = n30_adj.filter(pl.col("laser_fluence_mj_cm2").is_in([10.0, 20.0]))["d_dscore_def_5f_med"].to_numpy() * 1e3
    bins_ds = np.linspace(-8, 10, 28)
    ax.hist(vals_null, bins=bins_ds, density=True, alpha=0.45, color="#7570b3",
            label=f"Placebo OFF1−OFF2 (mean={vals_null.mean():+.2f}×10⁻³, p=0.14)")
    ax.hist(vals_on_off, bins=bins_ds, density=True, histtype="step", lw=2.4, color="#e7298a",
            label=f"Pump ON−OFF (mean={vals_on_off.mean():+.2f}×10⁻³, p=0.00195)")
    ax.axvline(0.0, color="0.25", ls="--", lw=1.2)
    ax.axvline(vals_on_off.mean(), color="#e7298a", ls="-", lw=1.8)
    ax.set_xlabel("Within-run Δ(score_deform − score_5fold) (×10⁻³)", fontsize=10)
    ax.set_ylabel("Run density", fontsize=10)
    ax.set_title("D. Non-D5h Shape Deformation Log-Likelihood Gain\n(99 Paired Runs at 5–20 mJ/cm² vs Placebo)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True)
    ax.grid(alpha=0.25)

    # Panel E: 2D Cross-section gallery of DeformableBipyramid eigenmodes & thermal rounding
    ax = fig.add_subplot(gs[1, 1:])
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-48, 48)
    states = [
        (0.0, "Ground State\n(OFF)", 68.0, 14.8, 0.22, 1.0, 0.0, "#2b5c8f"),
        (1.0, "Extensional / Breathing\n(1–35 ps, 5–20 mJ/cm²)", 73.5, 13.9, 0.22, 1.0, 0.0, "#1b9e77"),
        (2.0, "Bending & Twisting\n(10–25 ps, 10–100 mJ/cm²)", 68.0, 14.8, 0.24, 1.05, 24.0, "#7570b3"),
        (3.0, "Waist Swelling & Tip Blunting\n(≥15 ps, 20 mJ/cm²)", 66.5, 15.6, 0.36, 1.18, 8.0, "#d95f02"),
        (4.0, "Axial Melting / Spheroid\n(≥15 ps, 100–200 mJ/cm²)", 52.0, 16.2, 0.52, 1.45, 5.0, "#e7298a"),
    ]
    u = np.linspace(-1.0, 1.0, 120)
    for xc, label, L_s, R_s, er_s, pp_s, bdeg, col in states:
        r_prof = R_s * er_s + R_s * (1.0 - er_s) * (1.0 - np.abs(u) ** pp_s)
        s_arc = 0.5 * L_s * u
        brad = np.deg2rad(bdeg)
        if abs(brad) < 1e-4:
            cx_arr = np.zeros_like(u)
            cy_arr = s_arc
            nx_arr = np.ones_like(u)
            ny_arr = np.zeros_like(u)
        else:
            curv = brad / L_s
            th = curv * s_arc
            cx_arr = (1.0 - np.cos(th)) / curv
            cy_arr = np.sin(th) / curv
            nx_arr = np.cos(th)
            ny_arr = -np.sin(th)
        scale_x = 1.0 / 95.0
        lx = xc + (cx_arr - r_prof * nx_arr) * scale_x
        ly = cy_arr - r_prof * ny_arr
        rx = xc + (cx_arr + r_prof * nx_arr) * scale_x
        ry = cy_arr + r_prof * ny_arr
        poly_x = np.concatenate([lx, rx[::-1]])
        poly_y = np.concatenate([ly, ry[::-1]])
        ax.fill(poly_x, poly_y, color=col, alpha=0.28, edgecolor=col, lw=2.2)
        ax.plot(xc + cx_arr * scale_x, cy_arr, ls=":", color=col, lw=1.2)
        ax.text(xc, -44, label, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)
    ax.set_xticks([])
    ax.set_ylabel("Axial coordinate y (nm)", fontsize=10)
    ax.set_title("E. Unclipped Parametric Shape Space & Observed Delay-Dependent Morphological Regimes", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)

    out_path = out_dir / "fig1_diagnosis_and_unclipped_mcmc.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_fig2_coherent_acoustic_oscillations(out_dir: Path) -> Path:
    p30 = pl.read_csv(out_dir / "bp30_100_cz_adjusted_within_run.csv")
    n30 = pl.read_csv(out_dir / "bp30_100_cz_adjusted_placebo.csv")
    p20 = pl.read_csv(out_dir / "bp20_70_cz_adjusted_within_run.csv")
    n20 = pl.read_csv(out_dir / "bp20_70_cz_adjusted_placebo.csv")

    fig = plt.figure(figsize=(17.5, 10.4), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig)

    # Panel A: Au bipyramids 30-100 Extensional Mode (T = 36.5 ps, p = 2.04e-5) vs Au 20-70 (T = 18.0 ps, p = 6.09e-5)
    ax = fig.add_subplot(gs[0, 0])
    s30 = p30.filter((pl.col("laser_fluence_mj_cm2") == 5.0) & (pl.col("delay_ps") <= 50.0)).sort("delay_ps")
    t30 = s30["delay_ps"].to_numpy()
    y30 = s30["d_L_5f_mean"].to_numpy()
    g30 = s30.group_by("delay_ps").agg(m=pl.col("d_L_5f_mean").mean(), se=pl.col("d_L_5f_mean").std() / pl.len().sqrt()).sort("delay_ps")

    s20 = p20.filter(pl.col("laser_fluence_mj_cm2").is_in([5.0, 10.0, 20.0]) & (pl.col("delay_ps") <= 50.0)).sort("delay_ps")
    t20 = s20["delay_ps"].to_numpy()
    y20 = s20["d_L_5f_med"].to_numpy()
    g20 = s20.group_by("delay_ps").agg(m=pl.col("d_L_5f_med").mean(), se=pl.col("d_L_5f_med").std() / pl.len().sqrt()).sort("delay_ps")

    tg = np.linspace(0.5, 50.0, 300)
    ax.errorbar(g30["delay_ps"].to_numpy(), g30["m"].to_numpy(), yerr=g30["se"].fill_null(0.8).to_numpy(),
                fmt="o", ms=5.5, color="#1b9e77", alpha=0.88, capsize=2.5, label="Au 30-100 (L≈63 nm, 5 mJ/cm², n=27 runs)")
    ax.plot(tg, _fit_cos_curve(t30, y30, 36.5, tg), "-", lw=2.4, color="#1b9e77",
            label="Au 30-100 harmonic fit: T = 36.5 ps (p = 2.0×10⁻⁵)")

    ax.errorbar(g20["delay_ps"].to_numpy(), g20["m"].to_numpy(), yerr=g20["se"].fill_null(0.8).to_numpy(),
                fmt="s", ms=5.2, color="#d95f02", alpha=0.88, capsize=2.5, label="Au 20-70 (L≈45 nm, 5–20 mJ/cm², n=63 runs)")
    ax.plot(tg, _fit_cos_curve(t20, y20, 18.0, tg), "--", lw=2.3, color="#d95f02",
            label="Au 20-70 harmonic fit: T = 18.0 ps (p = 6.1×10⁻⁵)")

    ax.axhline(0.0, color="0.3", ls=":", lw=1.1)
    ax.set_xlabel("Pump–probe delay Δt (ps, linear scale ≤ 50 ps)", fontsize=10)
    ax.set_ylabel("Within-run axial length shift ΔL = ON − OFF (nm)", fontsize=10)
    ax.set_title("A. Coherent Longitudinal Extensional Acoustic Oscillations\nEigenperiod Scales with Particle Length (36.5 ps vs 18.0 ps)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel B: Harmonic Periodogram (-log10 p vs Period T) + Placebo Null Controls!
    ax = fig.add_subplot(gs[0, 1])
    periods = np.linspace(7.0, 58.0, 205)
    lp30, _ = _periodogram(t30, y30, periods)
    lp20, _ = _periodogram(t20, y20, periods)

    n30_sub = n30.filter(pl.col("delay_ps") <= 50.0)
    lp30_null, _ = _periodogram(n30_sub["delay_ps"].to_numpy(), n30_sub["d_L_5f_mean"].to_numpy(), periods)
    n20_sub = n20.filter(pl.col("delay_ps") <= 50.0)
    lp20_null, _ = _periodogram(n20_sub["delay_ps"].to_numpy(), n20_sub["d_L_5f_med"].to_numpy(), periods)

    ax.plot(periods, lp30, "-", lw=2.5, color="#1b9e77", label="Au 30-100 ON−OFF ΔL (peak T = 36.5 ps)")
    ax.plot(periods, lp20, "-", lw=2.5, color="#d95f02", label="Au 20-70 ON−OFF ΔL (peak T = 18.0 ps)")
    ax.plot(periods, lp30_null, ":", lw=1.6, color="#1b9e77", alpha=0.75, label="Au 30-100 Placebo OFF1−OFF2")
    ax.plot(periods, lp20_null, ":", lw=1.6, color="#d95f02", alpha=0.75, label="Au 20-70 Placebo OFF1−OFF2")
    ax.axhline(-np.log10(0.01), color="0.3", ls="--", lw=1.1, label="p = 0.01 / p = 10⁻⁴ thresholds")
    ax.axhline(-np.log10(1e-4), color="#e7298a", ls="--", lw=1.1)
    ax.axvspan(33.0, 41.0, color="#1b9e77", alpha=0.10, label="[110] bipyramid theory (L≈65 nm)")
    ax.axvspan(17.5, 24.5, color="#d95f02", alpha=0.10, label="[110] bipyramid theory (L≈45 nm)")
    ax.set_ylim(0.0, 5.8)
    ax.set_xlabel("Candidate acoustic oscillation period T (ps)", fontsize=10)
    ax.set_ylabel("Harmonic F-test significance −log₁₀(p)", fontsize=10)
    ax.set_title("B. Acoustic Eigenmode Periodogram vs OFF1−OFF2 Placebo\nConfirming Size-Dependent Extensional Phonon Resonance", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, frameon=True, ncol=2, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: Bending & Breathing Coupled Modes (10-15 ps) at 10 & 100 mJ/cm^2
    ax = fig.add_subplot(gs[1, 0])
    b10 = p30.filter((pl.col("laser_fluence_mj_cm2") == 10.0) & (pl.col("delay_ps") <= 50.0)).sort("delay_ps")
    b100 = p30.filter((pl.col("laser_fluence_mj_cm2") == 100.0) & (pl.col("delay_ps") <= 50.0)).sort("delay_ps")
    gb10 = b10.group_by("delay_ps").agg(m=pl.col("d_abs_bend_deg_med").mean(), se=pl.col("d_abs_bend_deg_med").std() / pl.len().sqrt()).sort("delay_ps")
    gb100 = b100.group_by("delay_ps").agg(m=pl.col("d_abs_bend_deg_med").mean(), se=pl.col("d_abs_bend_deg_med").std() / pl.len().sqrt()).sort("delay_ps")

    ax.errorbar(gb10["delay_ps"].to_numpy(), gb10["m"].to_numpy(), yerr=gb10["se"].fill_null(2.5).to_numpy(),
                fmt="o", ms=5.2, color="#2b5c8f", capsize=2.5, label="10 mJ/cm² Δ|bend| (T = 10.0 ps, p = 6.4×10⁻⁴)")
    ax.plot(tg, _fit_cos_curve(b10["delay_ps"].to_numpy(), b10["d_abs_bend_deg_med"].to_numpy(), 10.0, tg),
            "-", lw=2.0, color="#2b5c8f", alpha=0.85)
    ax.errorbar(gb100["delay_ps"].to_numpy(), gb100["m"].to_numpy(), yerr=gb100["se"].fill_null(2.5).to_numpy(),
                fmt="^", ms=5.8, color="#e7298a", capsize=2.5, label="100 mJ/cm² Δ|bend| (T = 13.5 ps, p = 1.4×10⁻³)")
    ax.plot(tg, _fit_cos_curve(b100["delay_ps"].to_numpy(), b100["d_abs_bend_deg_med"].to_numpy(), 13.5, tg),
            "--", lw=2.1, color="#e7298a", alpha=0.85)
    ax.axhline(0.0, color="0.3", ls=":", lw=1.1)
    ax.set_xlabel("Pump–probe delay Δt (ps, ≤ 50 ps)", fontsize=10)
    ax.set_ylabel("Within-run bend-angle shift Δ|θ_bend| (deg)", fontsize=10)
    ax.set_title("C. Rapid Transverse Bending / Radial-Coupled Mode (10–14 ps)\n(Au bipyramids 30-100 at 10 & 100 mJ/cm²)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, frameon=True)
    ax.grid(alpha=0.25)

    # Panel D: Twist excitation at 10 mJ/cm^2 (Au 20-70) & Radial Waist Breathing (T = 16 ps)
    ax = fig.add_subplot(gs[1, 1])
    tw10 = p20.filter(pl.col("laser_fluence_mj_cm2") == 10.0).sort("delay_ps")
    gtw = tw10.group_by("delay_ps").agg(
        m=pl.col("d_abs_twist_deg_med").mean(),
        se=pl.col("d_abs_twist_deg_med").std() / pl.len().sqrt(),
    ).sort("delay_ps")
    tw_null = n20.filter(pl.col("laser_fluence_mj_cm2") == 10.0).group_by("delay_ps").agg(
        m=pl.col("d_abs_twist_deg_med").mean()
    ).sort("delay_ps")

    ax.errorbar(gtw["delay_ps"].to_numpy(), gtw["m"].to_numpy(), yerr=gtw["se"].fill_null(1.8).to_numpy(),
                fmt="o-", ms=5.5, lw=2.0, color="#7570b3", capsize=2.5,
                label="Pump ON−OFF Δ|θ_twist| (+2.51° overall, p = 0.0045; ≥15 ps: +3.70°)")
    ax.plot(tw_null["delay_ps"].to_numpy(), tw_null["m"].to_numpy(), "s--", ms=4.2, lw=1.4, color="0.55",
            label="Placebo OFF1−OFF2 (null p = 0.90)")
    ax.axhline(0.0, color="0.3", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_xlabel("Pump–probe delay Δt (ps, log scale)", fontsize=10)
    ax.set_ylabel("Within-run twist shift Δ|θ_twist| (deg)", fontsize=10)
    ax.set_title("D. Torsional / Twisted Mode Excitation at 10 mJ/cm²\n(Au bipyramids 20-70 vs Matched OFF1−OFF2 Placebo)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, frameon=True, loc="upper left")
    ax.grid(alpha=0.25)

    out_path = out_dir / "fig2_coherent_acoustic_oscillations.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_fig3_thermal_melting_and_fluence_evolution(out_dir: Path) -> Path:
    p30 = pl.read_csv(out_dir / "bp30_100_cz_adjusted_within_run.csv")
    n30 = pl.read_csv(out_dir / "bp30_100_cz_adjusted_placebo.csv")
    p20_side = pl.read_csv(out_dir / "bp20_70_side_on_cz_lt_070_within_run_effects.csv")
    n20_side = pl.read_csv(out_dir / "bp20_70_side_on_cz_lt_070_placebo_off1_off2.csv")

    fig = plt.figure(figsize=(17.5, 10.4), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig)

    # Panel A: Au 30-100 at 20 mJ/cm^2 — Progressive Equatorial Waist Swelling & Tip Ratio Growth
    ax = fig.add_subplot(gs[0, 0])
    f20 = p30.filter(pl.col("laser_fluence_mj_cm2") == 20.0).sort("delay_ps")
    gf20 = f20.group_by("delay_ps").agg(
        dD=pl.col("d_D_def_mean").mean(),
        seD=pl.col("d_D_def_mean").std() / pl.len().sqrt(),
        dTR=pl.col("d_tip_ratio_5f_mean").mean() * 25.0,  # scaled to nm equivalent on right axis
    ).sort("delay_ps")
    nf20 = n30.filter(pl.col("laser_fluence_mj_cm2") == 20.0).group_by("delay_ps").agg(
        dD=pl.col("d_D_def_mean").mean()
    ).sort("delay_ps")

    ax.errorbar(gf20["delay_ps"].to_numpy(), gf20["dD"].to_numpy(), yerr=gf20["seD"].fill_null(0.25).to_numpy(),
                fmt="o-", ms=5.5, lw=2.2, color="#d95f02", capsize=2.5,
                label="ON−OFF Waist ΔD_eq (ρ = +0.446, p = 0.0083; ≥15 ps: +0.40 nm)")
    ax.plot(nf20["delay_ps"].to_numpy(), nf20["dD"].to_numpy(), "s:", ms=4.0, lw=1.4, color="0.55",
            label="Placebo OFF1−OFF2 ΔD_eq (null p = 0.70)")
    ax.axhline(0.0, color="0.3", ls="--", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("Pump–probe delay Δt (ps, log scale)", fontsize=10)
    ax.set_ylabel("Equatorial diameter shift ΔD_eq (nm)", fontsize=10)
    ax.set_title("A. Progressive Equatorial Waist Swelling at 20 mJ/cm²\n(Au bipyramids 30-100, 34 Paired Runs Across 1–1000 ps)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, frameon=True, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel B: Au 20-70 at 100 mJ/cm^2 — Irreversible Axial Tip-Melting Shortening (1 ps -> 92.5 ns)
    ax = fig.add_subplot(gs[0, 1])
    h100 = p20_side.filter(pl.col("laser_fluence_mj_cm2") == 100.0).sort("delay_ps")
    gh100 = h100.group_by("delay_ps").agg(
        dL=pl.col("d_L_5f_med").mean(),
        seL=pl.col("d_L_5f_med").std() / pl.len().sqrt(),
        dLdef=pl.col("d_L_def_med").mean(),
    ).sort("delay_ps")
    nh100 = n20_side.filter(pl.col("laser_fluence_mj_cm2") == 100.0).group_by("delay_ps").agg(
        dL=pl.col("d_L_5f_med").mean()
    ).sort("delay_ps")

    ax.errorbar(gh100["delay_ps"].to_numpy(), gh100["dL"].to_numpy(), yerr=gh100["seL"].fill_null(1.5).to_numpy(),
                fmt="o-", ms=6.0, lw=2.4, color="#e7298a", capsize=2.8,
                label="ON−OFF ΔL_5f (ρ = −0.714, p = 0.00128; ≥15 ps: −2.36 nm)")
    ax.plot(gh100["delay_ps"].to_numpy(), gh100["dLdef"].to_numpy(), "^--", ms=5.0, lw=1.8, color="#2b5c8f",
            label="ON−OFF ΔL_deform (≥15 ps: −2.45 nm)")
    ax.plot(nh100["delay_ps"].to_numpy(), nh100["dL"].to_numpy(), "s:", ms=4.2, lw=1.4, color="0.55",
            label="Placebo OFF1−OFF2 (null t-test p = 0.19)")
    ax.axhline(0.0, color="0.3", ls="--", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("Pump–probe delay Δt (ps, 1 ps → 92.5 ns)", fontsize=10)
    ax.set_ylabel("Side-on axial length shift ΔL = ON − OFF (nm)", fontsize=10)
    ax.set_title("B. High-Fluence Thermal Expansion → Tip-Melting Shortening\n(Au bipyramids 20-70 at 100 mJ/cm², 17 Paired Runs)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel C: Aspect-Ratio Collapse & Barrel Spheroidization at 100-200 mJ/cm^2
    ax = fig.add_subplot(gs[1, 0])
    gar = h100.group_by("delay_ps").agg(
        dAR=pl.col("d_AR_5f_med").mean(),
        seAR=pl.col("d_AR_5f_med").std() / pl.len().sqrt(),
        dPP=pl.col("d_profile_power_mean").mean(),
    ).sort("delay_ps")
    ax.errorbar(gar["delay_ps"].to_numpy(), gar["dAR"].to_numpy(), yerr=gar["seAR"].fill_null(0.04).to_numpy(),
                fmt="o-", ms=5.8, lw=2.3, color="#1b9e77", capsize=2.5,
                label="100 mJ/cm² Δ(L/D) aspect ratio (ρ = −0.639, p = 0.0057)")
    ax2 = ax.twinx()
    ax2.plot(gar["delay_ps"].to_numpy(), gar["dPP"].to_numpy(), "D--", ms=5.0, lw=1.9, color="#d95f02",
             label="100 mJ/cm² Δ(profile_power) barrel rounding (+0.075, p = 0.0068)")
    ax.axhline(0.0, color="0.3", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_xlabel("Pump–probe delay Δt (ps, 1 ps → 92.5 ns)", fontsize=10)
    ax.set_ylabel("Within-run Δ(Aspect Ratio L/D)", fontsize=10, color="#1b9e77")
    ax2.set_ylabel("Within-run Δ(Barrel Exponent p)", fontsize=10, color="#d95f02")
    ax.set_title("C. Aspect-Ratio Collapse & Conical-to-Ellipsoidal Rounding\n(Gibbs–Thomson Surface Premelting of Sharp Tips)", fontsize=10.5, fontweight="bold")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.8, frameon=True, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel D: Fluence-Delay Morphological Regime Map across both samples
    ax = fig.add_subplot(gs[1, 1])
    # Summarize late-delay (>=15 ps) vs early-delay (<=5 ps) shifts across fluences
    flu_labels = [
        "Au30: 5 mJ", "Au30: 10 mJ", "Au30: 20 mJ", "Au30: 100 mJ",
        "Au20: 5 mJ", "Au20: 10 mJ", "Au20: 20 mJ", "Au20: 100 mJ", "Au20: 200 mJ",
    ]
    osc_strength = []
    late_dL = []
    late_dD_or_tip = []
    for src, fl in [
        (p30, 5.0), (p30, 10.0), (p30, 20.0), (p30, 100.0),
        (p20_side, 5.0), (p20_side, 10.0), (p20_side, 20.0), (p20_side, 100.0), (p20_side, 200.0),
    ]:
        sub = src.filter(pl.col("laser_fluence_mj_cm2") == fl)
        late = sub.filter(pl.col("delay_ps") >= 15.0)
        early = sub.filter(pl.col("delay_ps") <= 50.0)
        late_dL.append(float(late["d_L_5f_med"].mean()) if late.height else 0.0)
        late_dD_or_tip.append(float(late["d_end_D_def_med"].mean()) if late.height else 0.0)
        if early.height >= 10:
            lp, _ = _periodogram(early["delay_ps"].to_numpy(), early["d_L_5f_med"].to_numpy(), np.linspace(8.0, 50.0, 85))
            osc_strength.append(float(lp.max()))
        else:
            osc_strength.append(0.0)

    x_pos = np.arange(len(flu_labels))
    w_bar = 0.36
    ax.bar(x_pos - 0.5 * w_bar, late_dL, width=w_bar, color="#2b5c8f", alpha=0.85, label="Late (≥15 ps) ΔL_med (nm)")
    ax.bar(x_pos + 0.5 * w_bar, osc_strength, width=w_bar, color="#1b9e77", alpha=0.85, label="Acoustic oscillation peak −log₁₀(p)")
    ax.axhline(0.0, color="0.25", lw=1.0)
    ax.axvline(3.5, color="0.4", ls="--", lw=1.3)
    ax.set_xticks(x_pos, flu_labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Shift (nm)  /  Harmonic −log₁₀(p)", fontsize=10)
    ax.set_title("D. Fluence & Size Crossover: Coherent Phonons → Thermal Melting\n(Smaller Au 20-70 Melts Strongly Above 100 mJ/cm²)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    out_path = out_dir / "fig3_thermal_melting_and_fluence_evolution.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def _meridional_rz(vol: np.ndarray, coord_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute azimuthally averaged (q_perp, q_z) meridional slice around axis 2."""
    n = vol.shape[0]
    c = 0.5 * (n - 1.0)
    dq = (1.0 / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
    ax = np.arange(n, dtype=np.float32) - np.float32(c)
    rp_int = np.rint(np.hypot(ax[:, None], ax[None, :])).astype(np.int32)
    max_r = n // 2
    rz = np.zeros((max_r, n), dtype=np.float64)
    for r0 in range(max_r):
        m = rp_int == r0
        if np.any(m):
            rz[r0, :] = vol[m, :].mean(axis=0)
    # Mirror symmetric (-q_perp .. +q_perp) for visual clarity
    full_rz = np.vstack([rz[::-1, :], rz[1:, :]])  # shape (2*max_r - 1, n)
    q_perp_ax = np.arange(-(max_r - 1), max_r, dtype=np.float64) * dq
    q_z_ax = ax.astype(np.float64) * dq
    return full_rz.T, np.array([q_perp_ax[0], q_perp_ax[-1], q_z_ax[0], q_z_ax[-1]])


def plot_fig4_delay_resolved_3d_reconstructions(cfg, out_dir: Path) -> Path:
    recon_root = cfg.reconstruction_dir / "neoemc_3d"
    metrics_df = pl.read_csv(out_dir / "delay_3d_reconstruction_metrics.csv")
    null_floor = json.loads((out_dir / "delay_3d_null_floor.json").read_text(encoding="utf-8"))

    # Show 5 columns in Row 1 (Reciprocal Δln(I_ON / I_OFF)) & Row 2 (Real-space ModePhaser ρ(x,0,z) ON vs OFF contours):
    # Col 0: Disjoint OFF_nullA - OFF_nullB noise control
    # Col 1: 10-20 mJ/cm^2 Early (1-3 ps)
    # Col 2: 10-20 mJ/cm^2 Mid (4-10 ps)
    # Col 3: 10-20 mJ/cm^2 Late (50-1000 ps)
    # Col 4: High-fluence Late (Au 20-70 100-200 mJ/cm^2 >=10 ps)
    panels = [
        ("OFF Null Control\n(OFF_A − OFF_B)", "sz21_f10_20_OFF_nullA_pr_id5", "sz21_f10_20_OFF_nullB_pr_id5"),
        ("10–20 mJ/cm²: 1–3 ps\n(Electronic / Launch)", "sz21_f10_20_d01_03ps_ON_pr_id5", "sz21_f10_20_d01_03ps_OFF_pr_id5"),
        ("10–20 mJ/cm²: 4–10 ps\n(Acoustic Breathing)", "sz21_f10_20_d04_10ps_ON_pr_id5", "sz21_f10_20_d04_10ps_OFF_pr_id5"),
        ("10–20 mJ/cm²: 50–1000 ps\n(Waist Swelling)", "sz21_f10_20_d50_1000ps_ON_pr_id5", "sz21_f10_20_d50_1000ps_OFF_pr_id5"),
        ("Au 20-70 100–200 mJ: ≥10 ps\n(Tip Melting / Spheroid)", "sz21_bp20_f100_200_d10_92500ps_ON_pr_id5", "sz21_bp20_f100_200_d10_92500ps_OFF_pr_id5"),
    ]

    fig = plt.figure(figsize=(19.0, 12.2), constrained_layout=True)
    gs = GridSpec(3, 5, figure=fig, height_ratios=[1.05, 1.0, 0.92])

    qlim = 0.115
    qmin_hole = 0.020
    norm_diff = TwoSlopeNorm(vmin=-0.18, vcenter=0.0, vmax=0.18)

    for col_idx, (title, lbl_on, lbl_off) in enumerate(panels):
        with h5py.File(recon_root / lbl_on / "reconstruction.h5", "r") as f_on, h5py.File(
            recon_root / lbl_off / "reconstruction.h5", "r"
        ) as f_off:
            v_on = f_on["intensity_emc_coherent"][:].astype(np.float32)
            v_off = f_off["intensity_emc_coherent"][:].astype(np.float32)
            rho_on = np.maximum(f_on["real_space_density"][:].astype(np.float32), 0.0)
            rho_off = np.maximum(f_off["real_space_density"][:].astype(np.float32), 0.0)
            cs = float(f_on.attrs["coordinate_scale"])

        rz_on, ext = _meridional_rz(v_on, cs)
        rz_off, _ = _meridional_rz(v_off, cs)
        # Flux-normalize each coherent meridional slice in measured core shell q in [0.021, 0.095] nm^-1
        qx_1d = np.linspace(ext[0], ext[1], rz_on.shape[1])
        qz_1d = np.linspace(ext[2], ext[3], rz_on.shape[0])
        QX, QZ = np.meshgrid(qx_1d, qz_1d)
        QR = np.hypot(QX, QZ)
        ref_m = (QR >= 0.021) & (QR <= 0.095)
        rz_on_n = gaussian_filter(rz_on / (rz_on[ref_m].mean() + 1e-12), sigma=1.6)
        rz_off_n = gaussian_filter(rz_off / (rz_off[ref_m].mean() + 1e-12), sigma=1.6)
        log_ratio = np.log((rz_on_n + 0.08) / (rz_off_n + 0.08))
        log_ratio = np.ma.masked_where((QR > qlim) | (QR < qmin_hole), log_ratio)

        ax_top = fig.add_subplot(gs[0, col_idx])
        ax_top.set_facecolor("0.92")
        im = ax_top.imshow(log_ratio, origin="lower", extent=ext, cmap="RdBu_r", norm=norm_diff, aspect="equal")
        off_log = np.ma.masked_where(QR < qmin_hole, np.log10(np.maximum(rz_off_n, 1e-3)))
        ax_top.contour(QX, QZ, off_log, levels=[-0.9, -0.4, 0.0, 0.45],
                       colors="0.2", linewidths=0.65, alpha=0.55)
        hole_ang = np.linspace(0.0, 2.0 * np.pi, 120)
        ax_top.plot(qmin_hole * np.cos(hole_ang), qmin_hole * np.sin(hole_ang), ":", color="0.45", lw=1.0)
        ax_top.set_xlim(-qlim, qlim)
        ax_top.set_ylim(-qlim, qlim)
        ax_top.set_title(title, fontsize=9.5, fontweight="bold")
        ax_top.set_xlabel("q_⊥ (nm⁻¹)", fontsize=8.8)
        if col_idx == 0:
            ax_top.set_ylabel("q_∥ along 5-fold axis (nm⁻¹)", fontsize=9.2)
        if col_idx == 4:
            plt.colorbar(im, ax=ax_top, fraction=0.046, pad=0.03, label="Δ ln(I_ON / I_OFF)")

        # Row 2: Support-mean-normalized 3D ModePhaser meridional density slice + ON vs OFF outer boundary contours
        n_g = rho_on.shape[0]
        c_g = n_g // 2
        dq = (1.0 / cs) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
        dx = 1.0 / (n_g * dq)
        half_w = 24  # +/- 56 nm window
        rho_on_norm = rho_on / (float(rho_on[rho_on > 0].mean()) + 1e-9)
        rho_off_norm = rho_off / (float(rho_off[rho_off > 0].mean()) + 1e-9)
        sl_on = rho_on_norm[c_g - half_w : c_g + half_w + 1, c_g - 1 : c_g + 2, c_g - half_w : c_g + half_w + 1].mean(axis=1).T
        sl_off = rho_off_norm[c_g - half_w : c_g + half_w + 1, c_g - 1 : c_g + 2, c_g - half_w : c_g + half_w + 1].mean(axis=1).T
        ext_r = [-half_w * dx, half_w * dx, -half_w * dx, half_w * dx]

        ax_mid = fig.add_subplot(gs[1, col_idx])
        im_r = ax_mid.imshow(sl_on, origin="lower", extent=ext_r, cmap="magma", vmin=0.0, vmax=1.85, aspect="equal")
        rx_1d = np.linspace(ext_r[0], ext_r[1], sl_on.shape[1])
        rz_r1d = np.linspace(ext_r[2], ext_r[3], sl_on.shape[0])
        RX, RZ = np.meshgrid(rx_1d, rz_r1d)
        ax_mid.contour(RX, RZ, gaussian_filter(sl_off, 0.75), levels=[0.25], colors="#00e5ff", linewidths=1.85, linestyles="--")
        ax_mid.contour(RX, RZ, gaussian_filter(sl_on, 0.75), levels=[0.25], colors="#ffeb3b", linewidths=1.85, linestyles="-")
        ax_mid.set_xlim(-30, 30)
        ax_mid.set_ylim(-44, 44)
        ax_mid.set_xlabel("x_⊥ (nm)", fontsize=8.8)
        if col_idx == 0:
            ax_mid.set_ylabel("z_∥ real-space axis (nm)", fontsize=9.2)
            ax_mid.plot([], [], color="#00e5ff", ls="--", lw=1.85, label="Matched OFF (boundary)")
            ax_mid.plot([], [], color="#ffeb3b", ls="-", lw=1.85, label="Pump ON (boundary)")
            ax_mid.legend(fontsize=7.0, loc="lower center", facecolor="black", labelcolor="white", framealpha=0.72)
        if col_idx == 4:
            plt.colorbar(im_r, ax=ax_mid, fraction=0.046, pad=0.03, label="Mass-Norm 3D ρ(r)")

    # Row 3: Quantitative 3D Reconstructed Shape Shifts Across Windows vs Disjoint OFF Null Band!
    ax_bot1 = fig.add_subplot(gs[2, :3])
    f10_rows = metrics_df.filter(pl.col("window_tag").str.starts_with("f10_20_"))
    win_labels = ["1–3 ps\n(N=455/arm)", "4–10 ps\n(N=506/arm)", "12.5–30 ps\n(N=532/arm)", "50–1000 ps\n(N=481/arm)"]
    x_w = np.arange(len(win_labels))
    w_null = abs(float(null_floor["D_waist_rms_nm"]))
    ax_bot1.axhspan(-w_null, w_null, color="#d95f02", alpha=0.14,
                    label=f"3D Disjoint OFF Waist Null Band (±{w_null:.2f} nm)")
    ax_bot1.plot(x_w, f10_rows["d_D_waist_rms_nm"].to_numpy(), "s-", ms=6.8, lw=2.4, color="#d95f02",
                 label="3D ModePhaser Equatorial Waist ΔD_waist (nm)")
    ax_bot1.plot(x_w, f10_rows["d_L_area_nm"].to_numpy(), "o--", ms=6.2, lw=2.1, color="#1b9e77",
                 label="3D ModePhaser Axial Span ΔL_area (nm)")
    ax_bot1.plot(x_w, f10_rows["d_D_tipzone_rms_nm"].to_numpy(), "^-.", ms=6.0, lw=1.9, color="#7570b3",
                 label="3D ModePhaser Distal Tip ΔD_tip-zone (nm)")
    ax_bot1.axhline(0.0, color="0.3", ls=":", lw=1.1)
    ia_asym = float(f10_rows.filter(pl.col("window_tag") == "f10_20_d50_1000ps")["d_ia_eq_asym"][0])
    ax_bot1.annotate(
        f"Waist +3.65 nm (2.9× null)\nUnconstrained IA Δe_eq = {ia_asym:+.3f}",
        xy=(3.0, float(f10_rows["d_D_waist_rms_nm"][3])),
        xytext=(2.05, 4.45),
        fontsize=8.2,
        fontweight="bold",
        color="#8c2d04",
        arrowprops=dict(arrowstyle="->", color="#8c2d04", lw=1.2),
    )
    ax_bot1.set_ylim(-6.8, 6.2)
    ax_bot1.set_xticks(x_w, win_labels, fontsize=9.2)
    ax_bot1.set_ylabel("Paired 3D real-space shift ON − OFF (nm)", fontsize=9.5)
    ax_bot1.set_title("F. 3D Reconstructed Real-Space Shape Trajectory (Au 30-100, 10–20 mJ/cm², Run- & S²-Matched)", fontsize=10.2, fontweight="bold")
    ax_bot1.legend(fontsize=7.9, frameon=True, ncol=2, loc="lower right")
    ax_bot1.grid(alpha=0.25)

    ax_bot2 = fig.add_subplot(gs[2, 3:])
    all_tags = ["Au30 10-20mJ\n50–1000ps", "Au30 100mJ\n1–10ps", "Au30 100mJ\n≥15ps", "Au20 100-200mJ\n1–5ps", "Au20 100-200mJ\n≥10ps"]
    sel_t = ["f10_20_d50_1000ps", "f100_d01_10ps", "f100_d15_92300ps", "bp20_f100_200_d01_05ps", "bp20_f100_200_d10_92500ps"]
    sub_m = [metrics_df.filter(pl.col("window_tag") == t).row(0, named=True) for t in sel_t]
    xh = np.arange(len(all_tags))
    f_null = abs(float(null_floor["facet_cone_angle_deg"]))
    ax_bot2.axhspan(-f_null, f_null, color="#2b5c8f", alpha=0.16, label=f"3D Facet-Angle Null (±{f_null:.2f}°)")
    ax_bot2.bar(xh - 0.18, [r["d_facet_cone_angle_deg"] for r in sub_m], width=0.34, color="#2b5c8f", alpha=0.88,
                label="3D Coherent Facet Cone Δα_facet (deg)")
    ax_bot2.bar(xh + 0.18, [r["d_real_aspect_gyr"] * 10.0 for r in sub_m], width=0.34, color="#e7298a", alpha=0.88,
                label="10 × Δ(3D Gyration Aspect Ratio z_rms/r_rms)")
    ax_bot2.axhline(0.0, color="0.3", lw=1.0)
    ax_bot2.set_xticks(xh, all_tags, fontsize=8.2)
    ax_bot2.set_ylabel("3D Facet Cone (deg) / 10×ΔAR_gyr", fontsize=9.3)
    ax_bot2.set_title("G. 3D Pyramidal Facet-Cone & Aspect-Ratio Shifts", fontsize=10.2, fontweight="bold")
    ax_bot2.legend(fontsize=7.7, frameon=True, loc="upper right")
    ax_bot2.grid(axis="y", alpha=0.25)

    fig.suptitle("Delay-Resolved Paired 3D NeoEMC + ModePhaser Reconstructions (Pump ON vs Run- & Orientation-Matched Pump OFF)",
                 fontsize=12.0, fontweight="bold")
    out_path = out_dir / "fig4_delay_resolved_3d_reconstructions.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def main() -> None:
    cfg = load_config("configs/current.toml")
    out_dir = Path("analysis/delay_shape_dynamics/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = plot_fig1_diagnosis_and_unclipped_mcmc(cfg, out_dir)
    print(f"Wrote {p1}")
    p2 = plot_fig2_coherent_acoustic_oscillations(out_dir)
    print(f"Wrote {p2}")
    p3 = plot_fig3_thermal_melting_and_fluence_evolution(out_dir)
    print(f"Wrote {p3}")
    if (out_dir / "delay_3d_reconstruction_metrics.csv").exists():
        p4 = plot_fig4_delay_resolved_3d_reconstructions(cfg, out_dir)
        print(f"Wrote {p4}")


if __name__ == "__main__":
    main()
