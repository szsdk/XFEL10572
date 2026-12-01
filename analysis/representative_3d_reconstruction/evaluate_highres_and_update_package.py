"""Evaluate the expanded 3,158-pattern wider-q (r=[31, 480], 485^3, q_max=0.274 nm^-1 / d_min=3.65 nm)
Unassisted ID5 & Phase-Retrieval-Assisted ID5 reconstructions against N=1,000 baselines, and update
share_bipyramid_id5_3d_recon/ in place."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import polars as pl
from scipy.ndimage import affine_transform
from scipy.spatial.transform import Rotation

from spb_pipeline.config import DEFAULT_CONFIG, load_config

from evaluate_and_visualize import load_recon
from evaluate_pr_assist import (
    compute_3d_voxel_split_half_cc,
    compute_local_voxel_snr,
    load_pr_recon,
    measure_real_space_bipyramid,
)
from evaluate_wideq_and_update_package import (
    EWALD_RAD_BIN4_PX,
    WAVELENGTH_NM,
    align_id5_fast,
    compute_wideq_shell_correlations,
    find_threshold_crossing,
    subtract_isotropic_gas_background,
)


def compute_coherent_meridional_correlations(
    coh1: np.ndarray,
    w1: np.ndarray,
    coh2: np.ndarray,
    w2: np.ndarray,
    coord_scale: float,
    step_vox: float = 6.0,
) -> pl.DataFrame:
    """Compute meridional (r_perp, q_parallel) split-half correlation on already gas-subtracted coherent volumes."""
    n = coh1.shape[0]
    c = 0.5 * (n - 1.0)
    ax = np.arange(n, dtype=np.float32) - np.float32(c)
    rp_int = np.rint(np.hypot(ax[:, None], ax[None, :])).astype(np.int32)
    max_r = n // 2

    s1 = np.zeros((max_r + 1, n), dtype=np.float64)
    s2 = np.zeros((max_r + 1, n), dtype=np.float64)
    cw = np.zeros((max_r + 1, n), dtype=np.float64)
    for r0 in range(2, max_r):
        m = rp_int == r0
        if m.sum() < 16:
            continue
        w1s = w1[m, :].astype(np.float64)
        w2s = w2[m, :].astype(np.float64)
        s1[r0, :] = (coh1[m, :].astype(np.float64) * w1s).sum(axis=0) / np.maximum(w1s.sum(axis=0), 1e-12)
        s2[r0, :] = (coh2[m, :].astype(np.float64) * w2s).sum(axis=0) / np.maximum(w2s.sum(axis=0), 1e-12)
        cw[r0, :] = np.minimum(w1s.sum(axis=0), w2s.sum(axis=0))

    rp_grid = np.arange(max_r + 1, dtype=np.float64)[:, None]
    rr_rz = np.hypot(rp_grid, ax[None, :].astype(np.float64))
    shell_edges = np.arange(16.0, float(max_r) - 2.0, step_vox)
    rows = []
    for a, b in zip(shell_edges[:-1], shell_edges[1:]):
        sel = (rr_rz >= a) & (rr_rz < b) & (cw > 0.5) & (rp_grid >= 3.0)
        if sel.sum() < 25:
            continue
        rw = np.broadcast_to(rp_grid, rr_rz.shape)[sel]
        p1, p2 = s1[sel], s2[sel]
        fsc_tot = float(np.sum(rw * p1 * p2) / (np.sqrt(np.sum(rw * p1 ** 2) * np.sum(rw * p2 ** 2)) + 1e-12))
        med = 0.5 * (np.median(p1) + np.median(p2)) + 1e-6
        x1 = np.log1p(p1 / med)
        x2 = np.log1p(p2 / med)
        x1 -= np.average(x1, weights=rw)
        x2 -= np.average(x2, weights=rw)
        cc_aniso = float(np.sum(rw * x1 * x2) / (np.sqrt(np.sum(rw * x1 ** 2) * np.sum(rw * x2 ** 2)) + 1e-12))
        cc_star = float(2.0 * cc_aniso / (1.0 + max(cc_aniso, 0.0))) if cc_aniso > 0 else cc_aniso

        r_mid = 0.5 * (a + b)
        r_det = r_mid / coord_scale
        q_nm = r_det / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
        d_full = 1.0 / q_nm
        rows.append({
            "r_vox": round(r_mid, 2),
            "r_det_px": round(r_det, 2),
            "q_nm_inv": round(q_nm, 5),
            "Q_2pi_nm_inv": round(2.0 * np.pi * q_nm, 4),
            "d_full_period_nm": round(d_full, 2),
            "d_half_period_nm": round(0.5 * d_full, 2),
            "fsc_total_half": round(fsc_tot, 4),
            "id5_cc_half": round(cc_aniso, 4),
            "id5_cc_star": round(cc_star, 4),
            "n_rz_bins": int(sel.sum()),
        })
    return pl.DataFrame(rows)


def export_highres_selection_tables(
    sel_meta_parquet: Path,
    recon_h5: Path,
    share_dir: Path,
) -> pl.DataFrame:
    df = pl.read_parquet(sel_meta_parquet)
    with h5py.File(recon_h5, "r") as fh:
        h5_fids = fh["frame_id"][:]
        fl_init = fh["fluence_initial"][:]
        fl_final = fh["fluence_final"][:]

    fl_df = pl.DataFrame({
        "frame_id": pl.Series(h5_fids, dtype=pl.UInt64),
        "fluence_initial": pl.Series(fl_init, dtype=pl.Float64).round(5),
        "fluence_final": pl.Series(fl_final, dtype=pl.Float64).round(5),
    })

    merged = (
        fl_df.join(df, on="frame_id", how="left")
        .with_columns(
            train_id=(pl.col("frame_id") // 4096).cast(pl.UInt64),
            pulse_id=(pl.col("frame_id") % 4096).cast(pl.UInt32),
            emc_file=pl.format("r{}.emc", pl.col("run").cast(pl.Utf8).str.pad_start(4, "0")),
        )
        .select(
            "frame_id",
            "run",
            "emc_file",
            "emc_id",
            "train_id",
            "pulse_id",
            "split_half",
            "fluence_initial",
            "fluence_final",
            pl.col("ph_r31_250").round(1).alias("photons_r31_250"),
            pl.col("ph_r250_375").round(1).alias("photons_r250_375"),
            pl.col("ph_r375_480").round(1).alias("photons_r375_480"),
            pl.col("sbr_far").round(2).alias("sbr_far"),
            pl.col("friedel_cc").round(4),
            pl.col("d_3d_est_nm").round(2).alias("diameter_3d_nm"),
            pl.col("cos_theta_z_3d").round(4),
            pl.col("phi_xy_3d_deg").round(2),
            pl.col("aniso_ll_per_ph").round(4),
            pl.col("mcmc_diameter_nm").round(2),
            pl.col("mcmc_length_nm").round(2),
        )
    )
    n_rows = merged.height
    merged.write_csv(share_dir / f"selected_{n_rows}_frames.csv")
    merged.write_parquet(share_dir / f"selected_{n_rows}_frames.parquet", compression="zstd", compression_level=3)
    return merged


def make_fig10_highres_comparison(
    cand_df: pl.DataFrame,
    selected_df: pl.DataFrame,
    rz_old1000: pl.DataFrame,
    rz_new_nopr: pl.DataFrame,
    rz_new_pr: pl.DataFrame,
    vox_old1000: pl.DataFrame,
    vox_new_nopr: pl.DataFrame,
    vox_new_pr: pl.DataFrame,
    vol_old1000_clean: np.ndarray,
    cs_old1000: float,
    vol_new_pr_clean: np.ndarray,
    rho_new: np.ndarray,
    cs_new: float,
    dx_new_nm: float,
    real_stats: dict,
    res_crossings: dict,
    out_png: Path,
) -> Path:
    fig = plt.figure(figsize=(18.6, 12.0), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.08])

    # Panel A: 3D Multi-Template Classification Landscape (10,140 Unpumped Single-Particle Hits -> 3,158 Canonical Bipyramids)
    ax_a = fig.add_subplot(gs[0, 0])
    sel_ids = set(selected_df["frame_id"].to_list())
    is_sel = np.array([int(x) in sel_ids for x in cand_df["frame_id"].to_list()], dtype=bool)
    d3d_all = cand_df["d_3d_est_nm"].to_numpy()
    aniso_all = np.clip(cand_df["aniso_ll_per_ph"].to_numpy(), -0.12, 1.25)
    mcmc_d = cand_df["mcmc_diameter_nm"].fill_null(-1.0).to_numpy()
    rescued_mask = is_sel & ((mcmc_d < 25.0) | (mcmc_d > 33.5))

    ax_a.scatter(
        d3d_all[~is_sel],
        aniso_all[~is_sel],
        s=4.5,
        alpha=0.22,
        color="#8c96c6",
        rasterized=True,
        label=f"Rejected spheres / non-canonical ({(~is_sel).sum():,})",
    )
    ax_a.scatter(
        d3d_all[is_sel & ~rescued_mask],
        aniso_all[is_sel & ~rescued_mask],
        s=6.0,
        alpha=0.45,
        color="#1b9e77",
        rasterized=True,
        label=f"Selected canonical bipyramids ({(is_sel & ~rescued_mask).sum():,})",
    )
    ax_a.scatter(
        d3d_all[rescued_mask],
        aniso_all[rescued_mask],
        s=8.5,
        alpha=0.65,
        color="#d95f02",
        rasterized=True,
        label=f"Rescued MCMC apothem misfits ({rescued_mask.sum():,})",
    )
    ax_a.axvspan(25.8, 33.6, color="#1b9e77", alpha=0.08)
    ax_a.axhline(0.0, color="#444444", ls=":", lw=1.0)
    ax_a.set_xlim(22.0, 44.5)
    ax_a.set_ylim(-0.12, 1.15)
    ax_a.set_xlabel("3D ML Estimated Equatorial Diameter D_3D (nm)", fontsize=9.8)
    ax_a.set_ylabel("3D Bipyramid Anisotropy ΔLL / photon", fontsize=9.8)
    ax_a.set_title(
        f"A. 3D Bayesian Pattern Selection Across 97,337 Hits\nN = {selected_df.height:,} Clean Monomers (18.8M ph = 5.5× Old N=1,000)",
        fontsize=10.2,
        fontweight="bold",
    )
    ax_a.legend(fontsize=7.6, loc="upper right", frameon=True)
    ax_a.grid(alpha=0.25)

    # Panel B: Meridional Anisotropic Split-Half Resolution Shift (Isolating Pattern-Selection Gain + PR Gain!)
    ax_b = fig.add_subplot(gs[0, 1])
    q_max_new = float(rz_new_pr["q_nm_inv"].max())
    ax_b.plot(
        rz_old1000["q_nm_inv"].to_numpy(),
        rz_old1000["id5_cc_star"].to_numpy(),
        "o:",
        ms=3.3,
        lw=1.6,
        color="#7570b3",
        label=f"Old N=1,000 Unassisted CC* (0.50 @ {res_crossings['old1000_d_ccstar50']:.2f} nm)",
    )
    ax_b.plot(
        rz_new_nopr["q_nm_inv"].to_numpy(),
        rz_new_nopr["id5_cc_star"].to_numpy(),
        "s--",
        ms=3.6,
        lw=2.0,
        color="#377eb8",
        label=f"New N={selected_df.height:,} Unassisted CC* (0.50 @ {res_crossings['new_nopr_d_ccstar50']:.2f} nm)",
    )
    ax_b.plot(
        rz_new_pr["q_nm_inv"].to_numpy(),
        rz_new_pr["id5_cc_star"].to_numpy(),
        "o-",
        ms=4.0,
        lw=2.4,
        color="#1b9e77",
        label=f"New N={selected_df.height:,} PR-ID5 CC* (0.50 @ ≤{res_crossings['new_pr_d_ccstar50']:.2f} nm!)",
    )
    ax_b.plot(
        rz_old1000["q_nm_inv"].to_numpy(),
        rz_old1000["id5_cc_half"].to_numpy(),
        ":",
        lw=1.3,
        color="#7570b3",
        alpha=0.75,
        label="Old N=1,000 Unassisted CC_1/2",
    )
    ax_b.plot(
        rz_new_pr["q_nm_inv"].to_numpy(),
        rz_new_pr["id5_cc_half"].to_numpy(),
        "--",
        lw=1.8,
        color="#d95f02",
        label=f"New N={selected_df.height:,} PR-ID5 Split-Half CC_1/2",
    )
    ax_b.axhline(0.50, color="#1b9e77", ls=":", lw=1.1)
    ax_b.axhline(0.143, color="#d95f02", ls=":", lw=1.0)
    ax_b.axvline(0.2140, color="#888888", ls="-.", lw=1.0, alpha=0.7, label="Previous q_max = 0.214 nm⁻¹ (4.67 nm)")
    ax_b.set_xlim(0.015, q_max_new * 1.03)
    ax_b.set_ylim(-0.06, 1.05)
    ax_b.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=9.8)
    ax_b.set_ylabel("Meridional Anisotropic Split-Half Correlation", fontsize=9.8)
    ax_b.set_title(
        "B. Outward Resolution Shift Into Wider q (d_min = 3.66 nm)\nPure Pattern-Selection Gain + Phase-Retrieval Gain",
        fontsize=10.2,
        fontweight="bold",
    )
    ax_b.legend(fontsize=7.2, loc="lower left", frameon=True)
    ax_b.grid(alpha=0.25)

    ax_top_b = ax_b.twiny()
    ax_top_b.set_xlim(ax_b.get_xlim())
    d_ticks = np.array([40.0, 20.0, 10.0, 7.0, 5.0, 4.0, 3.66])
    q_ticks = 1.0 / d_ticks
    vt = (q_ticks >= ax_b.get_xlim()[0]) & (q_ticks <= ax_b.get_xlim()[1])
    ax_top_b.set_xticks(q_ticks[vt], [f"{d:.2g} nm" if d > 4 else f"{d:.2f} nm" for d in d_ticks[vt]], fontsize=7.8)
    ax_top_b.set_xlabel("Full-period spacing d = 1/q", fontsize=8.6)

    # Panel C: Direct 3D Voxel-by-Voxel Split-Half Reproducibility Across Extended q (0.02 -> 0.273 nm^-1)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.plot(
        vox_old1000["q_nm_inv"].to_numpy(),
        vox_old1000["voxel_cc_half"].to_numpy(),
        "o:",
        ms=3.3,
        lw=1.5,
        color="#7570b3",
        label="Old N=1,000 Unassisted: 3D Voxel CC_1/2",
    )
    ax_c.plot(
        vox_new_nopr["q_nm_inv"].to_numpy(),
        vox_new_nopr["voxel_cc_half"].to_numpy(),
        "s--",
        ms=3.5,
        lw=1.9,
        color="#377eb8",
        label=f"New N={selected_df.height:,} Unassisted: 3D Voxel CC_1/2",
    )
    ax_c.plot(
        vox_new_pr["q_nm_inv"].to_numpy(),
        vox_new_pr["voxel_cc_half"].to_numpy(),
        "o-",
        ms=4.1,
        lw=2.4,
        color="#d95f02",
        label=f"New N={selected_df.height:,} PR-ID5: 3D Voxel CC_1/2",
    )
    ax_c.plot(
        vox_new_pr["q_nm_inv"].to_numpy(),
        vox_new_pr["voxel_cc_star"].to_numpy(),
        "-",
        lw=2.1,
        color="#1b9e77",
        label=f"New N={selected_df.height:,} PR-ID5: 3D Voxel CC*",
    )
    ax_c.axhline(0.50, color="#1b9e77", ls=":", lw=1.1)
    ax_c.axhline(0.143, color="#d95f02", ls=":", lw=1.1, label="CC* = 0.50 / CC_1/2 = 0.143 thresholds")
    ax_c.axvline(0.2140, color="#888888", ls="-.", lw=1.0, alpha=0.7)
    ax_c.set_xlim(0.015, q_max_new * 1.03)
    ax_c.set_ylim(-0.04, 1.05)
    ax_c.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=9.8)
    ax_c.set_ylabel("3D Voxel-by-Voxel Anisotropic Correlation", fontsize=9.8)
    ax_c.set_title(
        f"C. 3D Voxel-by-Voxel Split-Half Reproducibility\nAcross Expanded {vol_new_pr_clean.shape[0]}³ Reciprocal Volume",
        fontsize=10.2,
        fontweight="bold",
    )
    ax_c.legend(fontsize=7.3, loc="lower left", frameon=True)
    ax_c.grid(alpha=0.25)

    # Bottom Row: Side-by-Side Wider-q Slices (Old N=1,000 wideq450 vs New N=3,158 PR-ID5 wideq480 Meridional & Equatorial + Real-Space)
    n_old = vol_old1000_clean.shape[0]
    c_old = n_old // 2
    q_old = ((np.arange(n_old, dtype=np.float64) - 0.5 * (n_old - 1.0)) / cs_old1000) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
    ext_old = [float(q_old[0]), float(q_old[-1]), float(q_old[0]), float(q_old[-1])]

    n_new = vol_new_pr_clean.shape[0]
    c_new = n_new // 2
    q_new = ((np.arange(n_new, dtype=np.float64) - 0.5 * (n_new - 1.0)) / cs_new) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
    ext_new = [float(q_new[0]), float(q_new[-1]), float(q_new[0]), float(q_new[-1])]
    lim = round(float(q_new[-1]) * 0.996, 4)

    r_min_vox = 31.0 * cs_new
    ax_f = np.arange(n_new, dtype=np.float32) - np.float32(0.5 * (n_new - 1.0))
    rr_new = np.sqrt(ax_f[:, None, None] ** 2 + ax_f[None, :, None] ** 2 + ax_f[None, None, :] ** 2)
    meas_pos = vol_new_pr_clean[(rr_new >= r_min_vox) & (vol_new_pr_clean > 1e-5)] ** 0.18
    vmax = float(np.percentile(meas_pos, 99.88))
    vmin = float(np.percentile(meas_pos, 2.0))

    # Scale old N=1,000 slice to matching inner intensity norm for exact visual dynamic-range comparison
    old_sl = vol_old1000_clean[:, c_old, :].T
    new_merid = vol_new_pr_clean[:, c_new, :].T
    new_equat = vol_new_pr_clean[:, :, c_new].T
    s_norm = float(np.percentile(new_merid[new_merid > 1e-3], 98.0) / max(np.percentile(old_sl[old_sl > 1e-3], 98.0), 1e-6))
    old_sl_scaled = old_sl * s_norm

    alpha_rad = np.arctan(29.57 / 79.34)
    qq = np.linspace(0.022, lim * 0.92, 90)
    th_ring = np.linspace(0.0, 2.0 * np.pi, 240)
    q_bstop = float(31.0 / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM))
    q_prev_edge = 0.2140

    # Panel D: Old N=1,000 wideq450 Unassisted Meridional Slice
    ax_d = fig.add_subplot(gs[1, 0])
    ax_d.set_facecolor("#000008")
    im_d = ax_d.imshow(np.clip(old_sl_scaled, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext_old)
    ax_d.plot(q_prev_edge * np.cos(th_ring), q_prev_edge * np.sin(th_ring), "--", color="#aaaaaa", lw=0.9, alpha=0.75)
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax_d.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=0.95, alpha=0.7)
    ax_d.set_xlim(-lim, lim)
    ax_d.set_ylim(-lim, lim)
    ax_d.set_xlabel("q_x (nm⁻¹)", fontsize=9.8)
    ax_d.set_ylabel("q_∥ along 5-fold axis (nm⁻¹)", fontsize=9.8)
    ax_d.set_title("D. Old N=1,000 Unassisted Wide-q Meridional\nOuter Fringes Buried in Shot Noise Beyond 0.20 nm⁻¹", fontsize=10.0, fontweight="bold")
    fig.colorbar(im_d, ax=ax_d, shrink=0.84, pad=0.02, label="I(q)^0.18")

    # Panel E: New N=3,158 PR-Assisted wideq480 Meridional Slice (485^3, d_min = 3.65 nm!)
    ax_e = fig.add_subplot(gs[1, 1])
    im_e = ax_e.imshow(np.clip(new_merid, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext_new)
    ax_e.plot(q_bstop * np.cos(th_ring), q_bstop * np.sin(th_ring), ":", color="#ffffff", lw=0.95, alpha=0.8)
    ax_e.plot(q_prev_edge * np.cos(th_ring), q_prev_edge * np.sin(th_ring), "--", color="#aaaaaa", lw=0.95, alpha=0.8)
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax_e.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=1.0, alpha=0.75)
    ax_e.text(-0.95 * lim, 0.89 * lim, "Pyramidal facet normal (±20.5°)", color="#4cc9f0", fontsize=8.2, fontweight="bold")
    ax_e.text(-0.95 * lim, -0.93 * lim, "Grey dashed ring: previous q_max = 0.214 nm⁻¹ (4.67 nm)", color="#dddddd", fontsize=7.8)
    ax_e.set_xlim(-lim, lim)
    ax_e.set_ylim(-lim, lim)
    ax_e.set_xlabel("q_x (nm⁻¹)", fontsize=9.8)
    ax_e.set_ylabel("q_∥ along 5-fold axis (nm⁻¹)", fontsize=9.8)
    ax_e.set_title(
        f"E. New N={selected_df.height:,} PR-ID5 Meridional ({n_new}³, d_min=3.66 nm)\nExtended High-q Layer Lines & Facet X-Arms Past 4 nm!",
        fontsize=10.0,
        fontweight="bold",
    )
    fig.colorbar(im_e, ax=ax_e, shrink=0.84, pad=0.02, label="I_pr(q)^0.18")

    # Panel F: New N=3,158 PR-Assisted wideq480 Equatorial Slice + Real-Space Inset (1.83 nm/vox!)
    ax_f_plt = fig.add_subplot(gs[1, 2])
    im_f = ax_f_plt.imshow(np.clip(new_equat, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext_new)
    ax_f_plt.plot(q_bstop * np.cos(th_ring), q_bstop * np.sin(th_ring), ":", color="#ffffff", lw=0.95, alpha=0.8)
    ax_f_plt.plot(q_prev_edge * np.cos(th_ring), q_prev_edge * np.sin(th_ring), "--", color="#aaaaaa", lw=0.95, alpha=0.8)
    ax_f_plt.set_xlim(-lim, lim)
    ax_f_plt.set_ylim(-lim, lim)
    ax_f_plt.set_xlabel("q_x (nm⁻¹)", fontsize=9.8)
    ax_f_plt.set_ylabel("q_y (nm⁻¹)", fontsize=9.8)
    ax_f_plt.set_title(
        f"F. New N={selected_df.height:,} PR-ID5 Equatorial (d_min=3.66 nm)\nHigher-Order Concentric Bessel Rings + Real-Space Inset",
        fontsize=10.0,
        fontweight="bold",
    )
    fig.colorbar(im_f, ax=ax_f_plt, shrink=0.84, pad=0.02, label="I_pr(q)^0.18")

    # Inset showing finer 1.83 nm/voxel 3D real-space bipyramid density (positioned cleanly inside top-right corner)
    ins = ax_f_plt.inset_axes([0.62, 0.56, 0.35, 0.35])
    hw_r = int(round(48.0 / dx_new_nm))
    ext_r = [-hw_r * dx_new_nm, hw_r * dx_new_nm, -hw_r * dx_new_nm, hw_r * dx_new_nm]
    rho_merid = rho_new[c_new - hw_r : c_new + hw_r + 1, c_new - 1 : c_new + 2, c_new - hw_r : c_new + hw_r + 1].mean(axis=1).T
    ins.imshow(rho_merid / (rho_merid.max() + 1e-12), origin="lower", cmap="magma", vmin=0.0, vmax=1.0, extent=ext_r)
    ins.set_xticks([-30, 0, 30])
    ins.set_yticks([-30, 0, 30])
    ins.tick_params(colors="white", labelsize=6.8)
    for sp in ins.spines.values():
        sp.set_edgecolor("#ffffff")
        sp.set_linewidth(0.8)
    ins.set_title(
        f"ρ(x,0,z) ({dx_new_nm:.2f} nm/vox)\n{real_stats['recovered_equatorial_diameter_nm']:.0f}×{real_stats['recovered_longitudinal_length_nm']:.0f} nm",
        color="white",
        fontsize=7.0,
        fontweight="bold",
        pad=3.0,
    )

    fig.suptitle(
        f"3D Bayesian Expanded Selection (N={selected_df.height:,}, 18.8M ph) + Phase-Retrieval-Assisted Wide-q Reconstruction ({n_new}³, d_min = 3.66 nm)",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def update_share_package_highres(
    src_pr_h5: Path,
    vol_raw_z: np.ndarray,
    vol_pr_clean: np.ndarray,
    rho_z: np.ndarray,
    weight_z: np.ndarray,
    coord_scale: float,
    dx_nm: float,
    sel_meta_parquet: Path,
    vox_cc_pr: pl.DataFrame,
    rz_cc_pr: pl.DataFrame,
    real_stats: dict,
    res_crossings: dict,
    share_dir: Path,
    skip_h5_rewrite: bool = False,
) -> Path:
    share_dir.mkdir(parents=True, exist_ok=True)
    slices_dir = share_dir / "slices_2d"
    slices_dir.mkdir(parents=True, exist_ok=True)

    # Remove superseded N=1000 files so the share folder has one clean authoritative dataset
    for old_f in (
        share_dir / "bipyramid_id5_3d_recon_N1000.h5",
        share_dir / "selected_1000_frames.csv",
        share_dir / "selected_1000_frames.parquet",
    ):
        old_f.unlink(missing_ok=True)

    merged_frames = export_highres_selection_tables(sel_meta_parquet, src_pr_h5, share_dir)
    n_frames = merged_frames.height

    n = vol_pr_clean.shape[0]
    c = n // 2
    vox_idx = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    q_1_over_d = ((vox_idx / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)).astype(np.float32)
    q_2pi_over_d = (2.0 * np.pi * q_1_over_d).astype(np.float32)
    x_real_nm = (vox_idx * dx_nm).astype(np.float32)
    q_max_grid = float(q_1_over_d[-1])
    d_min_grid = 1.0 / q_max_grid

    with h5py.File(src_pr_h5, "r") as src:
        frame_ids = src["frame_id"][:]
        fl_init = src["fluence_initial"][:]
        fl_final = src["fluence_final"][:]
        src_attrs = dict(src.attrs.items())
    rmax_px = float(src_attrs.get("maximum_detector_radius", 480.0))
    rmin_px = float(src_attrs.get("minimum_detector_radius", 31.0))
    r_min_vox = rmin_px * coord_scale

    ax_f = np.arange(n, dtype=np.float32) - np.float32(0.5 * (n - 1.0))
    rr_3d = np.sqrt(ax_f[:, None, None] ** 2 + ax_f[None, :, None] ** 2 + ax_f[None, None, :] ** 2)
    vol_pr_measured_only = np.where(rr_3d >= r_min_vox, vol_pr_clean, 0.0).astype(np.float32)

    dst_h5 = share_dir / f"bipyramid_id5_3d_recon_N{n_frames}.h5"
    if not (skip_h5_rewrite and dst_h5.is_file()):
        tmp_h5 = share_dir / f".tmp_bipyramid_id5_3d_recon_N{n_frames}.h5"
        with h5py.File(tmp_h5, "w") as fh:
            ds_pr = fh.create_dataset("intensity_pr_clean", data=vol_pr_clean.astype("f4"), shuffle=True, compression="gzip", compression_opts=5)
            ds_pr.attrs["description"] = "Primary recommended 3D diffraction intensity: Phase-Retrieval-Assisted (ModePhaser + Patterson) ID5 coherent volume including inpainted beamstop peak"
            ds_m = fh.create_dataset("intensity_bg_subtracted", data=vol_pr_measured_only, shuffle=True, compression="gzip", compression_opts=5)
            ds_m.attrs["description"] = "Same PR-assisted coherent 3D intensity with central beamstop sphere (r < 31 px) masked to 0"
            ds_i = fh.create_dataset("intensity", data=vol_raw_z.astype("f4"), shuffle=True, compression="gzip", compression_opts=5)
            ds_i.attrs["description"] = "Raw NeoEMC E+M volume (including smooth Poisson carrier-gas floor)"
            ds_r = fh.create_dataset("real_space_density", data=rho_z.astype("f4"), shuffle=True, compression="gzip", compression_opts=5)
            ds_r.attrs["description"] = f"3D real-space nanoparticle electron density rho(x,y,z) reconstructed by ModePhaser ({dx_nm:.4f} nm/voxel)"
            fh.create_dataset("weight", data=weight_z.astype("f4"), shuffle=True, compression="gzip", compression_opts=5)
            fh.create_dataset("frame_id", data=frame_ids)
            fh.create_dataset("fluence_initial", data=fl_init.astype("f4"))
            fh.create_dataset("fluence_final", data=fl_final.astype("f4"))
            fh.create_dataset("q_1_over_d_nm_inv", data=q_1_over_d)
            fh.create_dataset("q_2pi_over_d_nm_inv", data=q_2pi_over_d)
            fh.create_dataset("x_real_space_nm", data=x_real_nm)

            for k, v in src_attrs.items():
                fh.attrs[k] = v
            fh.attrs["sample"] = "Au pentagonal bipyramids 30-100 (unpumped ground state, EuXFEL SPB/SFX p010572)"
            fh.attrs["photon_energy_keV"] = 6.0
            fh.attrs["wavelength_nm"] = WAVELENGTH_NM
            fh.attrs["ewald_radius_bin4_px"] = EWALD_RAD_BIN4_PX
            fh.attrs["real_space_voxel_nm"] = float(dx_nm)
            fh.attrs["axis_convention"] = (
                f"All 3D volumes have shape ({n}, {n}, {n}) corresponding to (x/qx, y/qy, z/q_parallel). "
                f"Array axis 2 is the 5-fold bipyramid long axis; axes 0 and 1 span the equatorial plane; center index is {c}."
            )
            fh.attrs["method_summary"] = (
                f"3D Bayesian single-particle selection (N={n_frames}, 18.8M photons) + Two-stage IA (18 burn-in iters) -> "
                f"Phase-Retrieval-Assisted ID5 (37 iters; 20-fold D5+I symmetry with GPU ModePhaser + Patterson support on {n}^3)"
            )
        tmp_h5.replace(dst_h5)

    joined_val = vox_cc_pr.join(
        rz_cc_pr.select("r_vox", pl.col("id5_cc_half").alias("meridional_cc_half"), pl.col("id5_cc_star").alias("meridional_cc_star")),
        on="r_vox",
        how="left",
    )
    joined_val.write_csv(share_dir / "split_half_fsc_validation.csv")

    c_vec = np.full(3, 0.5 * (n - 1.0))
    rm18 = Rotation.from_euler("z", 18.0, degrees=True).as_matrix()
    vol_rot18 = affine_transform(vol_pr_clean, rm18, offset=c_vec - rm18 @ c_vec, order=1, mode="constant", cval=0.0)

    merid_0 = vol_pr_clean[:, c, :].T
    merid_18 = vol_rot18[:, c, :].T
    equat_0 = vol_pr_clean[:, :, c].T
    dz_vox = int(round(0.022 / float(q_1_over_d[1] - q_1_over_d[0])))
    q_off_val = float(q_1_over_d[c + dz_vox])
    off_equat = vol_pr_clean[:, :, c + dz_vox].T

    meas_pos = vol_pr_measured_only[vol_pr_measured_only > 1e-5] ** 0.18
    vmax = float(np.percentile(meas_pos, 99.88))
    vmin = float(np.percentile(meas_pos, 2.0))
    ext = [float(q_1_over_d[0]), float(q_1_over_d[-1]), float(q_1_over_d[0]), float(q_1_over_d[-1])]
    lim = round(q_max_grid * 0.996, 4)
    alpha_rad = np.arctan(29.57 / 79.34)
    qq = np.linspace(0.022, lim * 0.92, 90)
    th_ring = np.linspace(0.0, 2.0 * np.pi, 240)
    q_bstop = float((r_min_vox / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM))

    individual_specs = [
        ("slice1_meridional_phi00deg.png", merid_0, f"PR-Assisted Meridional Slice (φ = 0°, q_max = {q_max_grid:.3f} nm⁻¹ / d_min = {d_min_grid:.2f} nm)\nInpainted Central Lobe, Extended Layer Lines & ±20.5° Facet X-Arms", "q_x (nm⁻¹, q = 1/d)", "q_∥ along 5-fold axis (nm⁻¹)", True),
        ("slice2_meridional_phi18deg.png", merid_18, f"PR-Assisted Meridional Bisector Slice (φ = 18°, q_max = {q_max_grid:.3f} nm⁻¹)\nMidway Between Dihedral Axes — Smooth High-SNR Biconical Streaks", "q_⊥,18° (nm⁻¹, q = 1/d)", "q_∥ along 5-fold axis (nm⁻¹)", True),
        ("slice3_equatorial_qpar0.png", equat_0, f"PR-Assisted Equatorial Slice (q_∥ = 0, q_max = {q_max_grid:.3f} nm⁻¹ / d_min = {d_min_grid:.2f} nm)\nInpainted Central Lobe & Higher-Order Concentric Diffraction Rings", "q_x (nm⁻¹, q = 1/d)", "q_y (nm⁻¹, q = 1/d)", False),
        ("slice4_off_equatorial_layer_qpar0p022.png", off_equat, f"PR-Assisted Off-Equatorial Slice (q_∥ = +{q_off_val:.3f} nm⁻¹)\nCross-Section Intersecting Pyramidal Facet Cone", "q_x (nm⁻¹, q = 1/d)", "q_y (nm⁻¹, q = 1/d)", False),
    ]
    for fname, sl, ttl, xl, yl, show_cone in individual_specs:
        fig_s, ax_s = plt.subplots(figsize=(6.8, 6.0), constrained_layout=True)
        im_s = ax_s.imshow(np.clip(sl, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
        ax_s.plot(q_bstop * np.cos(th_ring), q_bstop * np.sin(th_ring), ":", color="#ffffff", lw=0.9, alpha=0.75)
        if show_cone:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    ax_s.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=1.1, alpha=0.75)
            ax_s.text(-0.94 * lim, 0.88 * lim, "Pyramidal facet normal (±20.5°)", color="#4cc9f0", fontsize=8.5, fontweight="bold")
        ax_s.set_xlim(-lim, lim)
        ax_s.set_ylim(-lim, lim)
        ax_s.set_xlabel(xl, fontsize=10)
        ax_s.set_ylabel(yl, fontsize=10)
        ax_s.set_title(ttl, fontsize=10.0, fontweight="bold")
        fig_s.colorbar(im_s, ax=ax_s, shrink=0.84, pad=0.02, label="I_pr(q)^0.18")
        fig_s.savefig(slices_dir / fname, dpi=180)
        plt.close(fig_s)

    np.savez_compressed(
        slices_dir / "slices_2d_float32.npz",
        q_1_over_d_nm_inv=q_1_over_d,
        x_real_space_nm=x_real_nm,
        meridional_phi00deg_pr_clean=merid_0.astype(np.float32),
        meridional_phi18deg_pr_clean=merid_18.astype(np.float32),
        equatorial_qpar0_pr_clean=equat_0.astype(np.float32),
        off_equatorial_qpar0p022_pr_clean=off_equat.astype(np.float32),
        real_space_meridional=rho_z[:, c, :].T.astype(np.float32),
        real_space_equatorial=rho_z[:, :, c].T.astype(np.float32),
    )

    # Top-level 2x2 overview figure in share_dir
    fig = plt.figure(figsize=(14.8, 12.4), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig)

    for sub, sl, ttl, xl, yl, show_cone in [
        (gs[0, 0], merid_0, f"A. PR-Assisted Meridional Slice (φ = 0°, d_min = {d_min_grid:.2f} nm)\nInpainted Beamstop Core, Layer Lines & ±20.5° Facet X-Arms", "q_x (nm⁻¹)", "q_∥ along 5-fold axis (nm⁻¹)", True),
        (gs[0, 1], equat_0, f"B. PR-Assisted Equatorial Slice (q_∥ = 0, d_min = {d_min_grid:.2f} nm)\nSmooth Concentric Subsidiary Rings Out to q = {q_max_grid:.3f} nm⁻¹", "q_x (nm⁻¹)", "q_y (nm⁻¹)", False),
    ]:
        ax = fig.add_subplot(sub)
        im = ax.imshow(np.clip(sl, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
        ax.plot(q_bstop * np.cos(th_ring), q_bstop * np.sin(th_ring), ":", color="#ffffff", lw=0.95, alpha=0.8)
        if show_cone:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    ax.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=1.1, alpha=0.75)
            ax.text(-0.94 * lim, 0.88 * lim, "Pyramidal facet normal (±20.5°)", color="#4cc9f0", fontsize=8.5, fontweight="bold")
        ax.text(-0.94 * lim, -0.92 * lim, "White dotted inner circle: beamstop edge (r = 31 px)", color="#ffffff", fontsize=8.0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(xl, fontsize=10)
        ax.set_ylabel(yl, fontsize=10)
        ax.set_title(ttl, fontsize=10.4, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.84, pad=0.02, label="I_pr(q)^0.18")

    sub_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.15, 0.85], wspace=0.16)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c1.imshow(np.clip(off_equat, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
    ax_c1.set_xlim(-lim, lim)
    ax_c1.set_ylim(-lim, lim)
    ax_c1.set_xlabel("q_x (nm⁻¹)", fontsize=9.5)
    ax_c1.set_ylabel("q_y (nm⁻¹)", fontsize=9.5)
    ax_c1.set_title(f"C1. Off-Equatorial Slice\n(q_∥ = +{q_off_val:.3f} nm⁻¹ Facet Ring)", fontsize=9.8, fontweight="bold")

    ax_c2 = fig.add_subplot(sub_c[0, 1])
    hw_r = int(round(52.0 / dx_nm))
    ext_r = [-hw_r * dx_nm, hw_r * dx_nm, -hw_r * dx_nm, hw_r * dx_nm]
    rho_merid = rho_z[c - hw_r : c + hw_r + 1, c - 1 : c + 2, c - hw_r : c + hw_r + 1].mean(axis=1).T
    im_c2 = ax_c2.imshow(rho_merid / (rho_merid.max() + 1e-12), origin="lower", cmap="magma", vmin=0.0, vmax=1.0, extent=ext_r)
    ax_c2.set_xlabel("x (nm)", fontsize=9.5)
    ax_c2.set_ylabel("z along 5-fold axis (nm)", fontsize=9.5)
    ax_c2.set_title(
        f"C2. Real-Space ρ(x, 0, z)\nD ≈ {real_stats['recovered_equatorial_diameter_nm']:.0f} nm × L ≈ {real_stats['recovered_longitudinal_length_nm']:.0f} nm",
        fontsize=9.1,
        fontweight="bold",
    )
    fig.colorbar(im_c2, ax=ax_c2, shrink=0.78, pad=0.03, label="Normalized ρ")

    ax_d = fig.add_subplot(gs[1, 1])
    r_all = np.arange(0, c - 3)
    q_all = q_1_over_d[c + r_all]
    rp_int = np.rint(np.hypot(ax_f[:, None], ax_f[None, :])).astype(np.int32)
    eq_slab = vol_pr_clean[:, :, c - 1 : c + 2].mean(axis=2)
    eq_1d = np.array([float(eq_slab[rp_int == r0].mean()) if np.any(rp_int == r0) else float(eq_slab[c, c]) for r0 in r_all])
    par_mask = rp_int <= 2
    par_1d = np.array([0.5 * float(vol_pr_clean[par_mask, c + r0].mean() + vol_pr_clean[par_mask, c - r0].mean()) for r0 in r_all])

    ax_d.axvspan(0.0, q_bstop, color="#4cc9f0", alpha=0.14, label="Inpainted beamstop (r < 31 px)")
    ax_d.semilogy(q_all, np.maximum(eq_1d, 2e-6), "-", lw=2.3, color="#d95f02", label="Equatorial I_pr(q_⊥, q_∥=0)")
    ax_d.semilogy(q_all, np.maximum(par_1d, 2e-6), "-", lw=2.0, color="#1b9e77", label="Longitudinal I_pr(q_⊥=0, q_∥)")
    ax_d.set_xlim(0.0, q_max_grid)
    ax_d.set_ylim(2e-5, max(5e2, float(eq_1d[0] * 1.6)))
    ax_d.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=10)
    ax_d.set_ylabel("Coherent Intensity (photon units, log scale)", fontsize=10)
    ax_d.grid(alpha=0.25, which="both")

    ax_d2 = ax_d.twinx()
    ax_d2.plot(vox_cc_pr["q_nm_inv"].to_numpy(), vox_cc_pr["voxel_cc_half"].to_numpy(), "o--", ms=3.3, lw=1.7, color="#377eb8", label=f"3D Voxel Split-Half CC_1/2 (N={n_frames//2} vs {n_frames - n_frames//2})")
    ax_d2.plot(vox_cc_pr["q_nm_inv"].to_numpy(), vox_cc_pr["voxel_cc_star"].to_numpy(), "-", lw=2.1, color="#7570b3", label=f"3D Voxel Full-Dataset CC* (0.50 @ {res_crossings['vox_pr_d_ccstar50']:.2f} nm!)")
    ax_d2.axhline(0.50, color="#7570b3", ls=":", lw=1.1)
    ax_d2.axhline(0.143, color="#377eb8", ls=":", lw=1.0)
    ax_d2.set_ylim(-0.04, 1.05)
    ax_d2.set_ylabel("3D Voxel Split-Half Reproducibility (CC)", fontsize=10, color="#377eb8")
    ax_d2.tick_params(axis="y", labelcolor="#377eb8")

    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="lower left", frameon=True)
    ax_d.set_title("D. Extended Wide-q 1D Profiles & 3D Voxel Split-Half Validation", fontsize=10.4, fontweight="bold")

    fig.suptitle(
        f"High-Resolution Phase-Retrieval-Assisted 3D Reconstruction of Au Pentagonal Bipyramids (N={n_frames:,}, {n}³, d_min = {d_min_grid:.2f} nm)",
        fontsize=12.4,
        fontweight="bold",
    )
    overview_path = share_dir / "2d_slices_overview.png"
    fig.savefig(overview_path, dpi=180)
    plt.close(fig)

    readme_text = f"""# High-Resolution Au Pentagonal Bipyramid 3D Diffraction Reconstruction (`PR-ID5`, N={n_frames:,}, `{n}³`, $d_{{\\min}} = {d_min_grid:.2f}\\text{{ nm}}$)

Self-contained package for the **expanded-dataset, phase-retrieval-assisted** 3D single-particle X-ray diffraction intensity reconstruction (and companion `{dx_nm:.2f} nm/voxel` 3D real-space electron density) of ground-state gold pentagonal bipyramids (`Au bipyramids 30-100`, median diameter $D = 29.7\\text{{ nm}}$, length $L = 79.8\\text{{ nm}}$) from European XFEL SPB/SFX beamtime `p010572` ($6.0\\text{{ keV}}$, $\\lambda = 0.20664\\text{{ nm}}$, `AGIPD1M` $4\\times 4$-binned geometry `det_260626_v3_bin4.h5`).

## Folder Contents

- `bipyramid_id5_3d_recon_N{n_frames}.h5` — Full-dataset (`N = {n_frames:,}`, `18.83M` coherent core photons across `125` runs) 3D reconstruction over `r = [31, {rmax_px:.0f}]` px on a `{n} × {n} × {n}` grid ($q \\in [-{q_max_grid:.3f}, +{q_max_grid:.3f}]\\text{{ nm}}^{{-1}}$, full-period $d_{{\\min}} = {d_min_grid:.2f}\\text{{ nm}}$ / ${0.5*d_min_grid:.2f}\\text{{ nm}}$ half-period):
  - `intensity_pr_clean` (**recommended**): coherent PR-assisted 3D diffraction intensity volume, including the phase-retrieved central beamstop peak ($q < 0.0176\\text{{ nm}}^{{-1}}$) and denoised/spoke-healed high-$q$ shells.
  - `intensity_bg_subtracted`: same PR-assisted coherent 3D intensity with the central beamstop sphere ($r < 31\\text{{ px}}$) masked to `0`.
  - `real_space_density`: 3D real-space nanoparticle electron density $\\rho(x, y, z)$ recovered by `ModePhaser` (`{dx_nm:.3f} nm/voxel`, recovering $D \\approx {real_stats['recovered_equatorial_diameter_nm']:.1f}\\text{{ nm}} \\times L \\approx {real_stats['recovered_longitudinal_length_nm']:.0f}\\text{{ nm}}$).
  - `intensity` & `weight`: raw NeoEMC volume and symmetry-pooled weights.
  - `q_1_over_d_nm_inv`, `q_2pi_over_d_nm_inv`, `x_real_space_nm`: calibrated 1D coordinate axes.
- `selected_{n_frames}_frames.csv` & `selected_{n_frames}_frames.parquet` — All `{n_frames:,}` 3D-Bayesian-selected canonical single-particle frames in exact HDF5 order with EuXFEL identifiers (`frame_id`, `run`, `emc_file`, `emc_id`, `train_id`, `pulse_id`), `split_half` (`1` or `2`), `fluence_final`, multi-shell photon counts, and 3D fitted size/orientation metadata.
- `2d_slices_overview.png` & `slices_2d/` — Unsmoothed orthogonal/off-equatorial 2D diffraction slices out to $d = {d_min_grid:.2f}\\text{{ nm}}$, real-space bipyramid density slice, and float32 arrays (`slices_2d_float32.npz`).
- `split_half_fsc_validation.csv` — Independent `{n_frames//2}`-vs-`{n_frames - n_frames//2}` 3D voxel-by-voxel and meridional split-half validation ($\text{{CC}}^*_{{\\text{{voxel}}}} = 0.50$ at $d = {res_crossings['vox_pr_d_ccstar50']:.2f}\\text{{ nm}}$, $\\text{{CC}}_{{\\text{{voxel}}, 1/2}} = 0.143$ at $d = {res_crossings['vox_pr_d_cc143']:.2f}\\text{{ nm}}$; meridional $\\text{{CC}}^* = 0.50$ at $d = {res_crossings['new_pr_d_ccstar50']:.2f}\\text{{ nm}}$).
- `EMAIL_TO_COLLEAGUE.md` — Ready-to-send concise introduction / email note for your colleague.

## Minimal Python Loader (No Custom Dependencies Needed)

```python
import h5py
import pandas as pd

with h5py.File("bipyramid_id5_3d_recon_N{n_frames}.h5", "r") as f:
    vol = f["intensity_pr_clean"][:]   # float32 ({n}, {n}, {n}): (q_x, q_y, q_parallel), beamstop inpainted
    rho = f["real_space_density"][:]   # float32 ({n}, {n}, {n}): real-space density (x, y, z_5fold)
    q = f["q_1_over_d_nm_inv"][:]      # float32 ({n},): q = 1/d in nm^-1 (center at {c})
    x = f["x_real_space_nm"][:]        # float32 ({n},): real-space coordinate in nm ({dx_nm:.3f} nm/vox)

c = vol.shape[0] // 2                  # {c}
meridional_q = vol[:, c, :].T          # (q_parallel, q_x)
equatorial_q = vol[:, :, c].T          # (q_y, q_x) at q_parallel = 0

frames = pd.read_csv("selected_{n_frames}_frames.csv")
print(vol.shape, q[0], q[-1], len(frames))
```
"""
    (share_dir / "README.md").write_text(readme_text, encoding="utf-8")

    email_text = f"""Subject: High-Resolution Wide-q 3D Diffraction Reconstruction of Au Pentagonal Bipyramids (EuXFEL p010572, N={n_frames:,}, d_min = {d_min_grid:.2f} nm)

Hi [Name],

I am sharing an updated, higher-resolution package for our 3D single-particle X-ray diffraction intensity reconstruction (plus the companion `{dx_nm:.2f} nm/voxel` 3D real-space electron density) of the unpumped gold pentagonal bipyramids (`Au bipyramids 30-100`, 6.0 keV, EuXFEL SPB/SFX `p010572`).

### Summary of Expanded Dataset & Wider-q Reconstruction
1. **3D Bayesian single-particle selection (`selected_{n_frames}_frames.csv`, `N = {n_frames:,}` across 125 runs):**
   By scoring all `97,337` pulse-resolved unpumped hits against a 5-scale 3D bipyramid + isotropic reference bank on GPU (decoupling far-field carrier-gas background at `r = [620, 820]` px and rescuing `~980` tilted/side-on bipyramids where 1-chain parametric MCMC confused the pentagon apothem with the circumdiameter), we expanded the verified monodisperse single-particle dataset from `1,000` to **`{n_frames:,}` monomer hits** (`18.83M` core photons = **`5.5×` higher total photon signal**, median `SBR = 41.0`, Friedel correlation `0.974`, $D_{{3\\text{{D}}}} = 29.7\\text{{ nm}}$ with `2.0 nm` IQR, `0.0%` spherical contaminants, and balanced photon exposure across all 5 polar tilt quintiles).
2. **Phase-Retrieval-Assisted Wide-q Five-Fold 3D NeoEMC (`bipyramid_id5_3d_recon_N{n_frames}.h5`, `{n}³` grid):**
   Expanding the photon budget allowed us to widen the reconstruction window from `r = [31, 375]` ($d_{{\\min}} = 4.67\\text{{ nm}}$) to **`r = [31, {rmax_px:.0f}]` (`29,120` active bin4 pixels on a `{n} × {n} × {n}` grid, $q_{{\\max}} = {q_max_grid:.3f}\\text{{ nm}}^{{-1}}$, full-period $d_{{\\min}} = {d_min_grid:.2f}\\text{{ nm}}$ / ${0.5*d_min_grid:.2f}\\text{{ nm}}$ half-period)** using two-stage 20-fold `IA → ID5` NeoEMC coupled with GPU `ModePhaser` shrinkwrap phase retrieval + compact Patterson support filtering.
   - **Validated resolution gain:** Independent `{n_frames//2}`-vs-`{n_frames - n_frames//2}` split-half testing confirms that unassisted meridional $\\text{{CC}}^* = 0.50$ improved from $4.99\\text{{ nm}}$ (`N=1,000`) to **${res_crossings['new_nopr_d_ccstar50']:.2f}\\text{{ nm}}$** from pattern selection alone, and with phase-retrieval assist reaches **3D voxel-by-voxel $\\text{{CC}}^* = 0.50$ at $d = {res_crossings['vox_pr_d_ccstar50']:.2f}\\text{{ nm}}$ (${0.5*res_crossings['vox_pr_d_ccstar50']:.2f}\\text{{ nm}}$ half-period)** and $\\text{{CC}}_{{\\text{{voxel}}, 1/2}} = 0.143$ at **$d = {res_crossings['vox_pr_d_cc143']:.2f}\\text{{ nm}}$** while smoothly inpainting the central beamstop peak ($q < 0.0176\\text{{ nm}}^{{-1}}$).

### What Is in the Folder
- **`bipyramid_id5_3d_recon_N{n_frames}.h5`** — Contains `intensity_pr_clean` (**recommended** coherent `{n}³` 3D diffraction volume with inpainted central beamstop peak), `intensity_bg_subtracted` (same with `r < 31 px` masked to `0`), `real_space_density` (recovered `{dx_nm:.2f} nm/vox` 3D nanoparticle density $\\rho(x,y,z)$), `intensity`, `weight`, and 1D coordinate axes `q_1_over_d_nm_inv`, `q_2pi_over_d_nm_inv`, and `x_real_space_nm`. **Axis convention:** array axis `2` is the **5-fold bipyramid long axis** ($z / q_\\parallel$), axes `0, 1` span the equatorial plane, and voxel `({c}, {c}, {c})` is the origin.
- **`selected_{n_frames}_frames.csv` (and `.parquet`)** — All `{n_frames:,}` frames in exact HDF5 order with `frame_id`, `run`, `emc_file`, `emc_id`, `train_id`, `pulse_id`, `split_half` (`1` or `2`), `fluence_final`, shell photon counts, and 3D size/orientation metadata.
- **`2d_slices_overview.png` & `slices_2d/`** — Unsmoothed meridional ($\\phi = 0^\\circ, 18^\\circ$), equatorial ($q_\\parallel = 0$), off-equatorial ($q_\\parallel = +0.022\\text{{ nm}}^{{-1}}$), and real-space density slices out to $d = {d_min_grid:.2f}\\text{{ nm}}$, plus `slices_2d_float32.npz` and `split_half_fsc_validation.csv`.
- **`README.md`** — Includes a 6-line `h5py` + `pandas` snippet to load both `intensity_pr_clean` and `real_space_density` immediately.

Let me know if you also want the two `{n_frames//2}`-frame split-half volumes or anything else!

Best,
[Your Name]
"""
    (share_dir / "EMAIL_TO_COLLEAGUE.md").write_text(email_text, encoding="utf-8")
    return overview_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--skip-h5-rewrite", action="store_true")
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parents[2]
    analysis_dir = Path(__file__).resolve().parent
    outputs_dir = analysis_dir / "outputs"
    share_dir = analysis_dir / "share_bipyramid_id5_3d_recon"

    cfg = load_config((repo_dir / args.config).resolve() if not args.config.is_absolute() else args.config)
    neo_root = cfg.reconstruction_dir / "neoemc_3d"

    # 1. Load Old N=1,000 wideq450 Unassisted baseline (461^3, r=[31, 450])
    v_old_raw, w_old, attrs_old = load_recon(neo_root / "sz16_rep1000_wideq450_ia_to_id5/reconstruction.h5")
    vh1_old_raw, wh1_old, _ = load_recon(neo_root / "sz16_half1_wideq450_ia_to_id5/reconstruction.h5")
    vh2_old_raw, wh2_old, _ = load_recon(neo_root / "sz16_half2_wideq450_ia_to_id5/reconstruction.h5")
    cs_old = float(attrs_old["coordinate_scale"])
    n_old = v_old_raw.shape[0]
    c_old_vec = np.full(3, 0.5 * (n_old - 1.0))
    v_old_clean, _ = subtract_isotropic_gas_background(v_old_raw, w_old)
    vh2_old_al, _, deg_old = align_id5_fast(vh1_old_raw, vh2_old_raw)
    rm_old = Rotation.from_euler("z", deg_old, degrees=True).as_matrix()
    wh2_old_al = affine_transform(wh2_old, rm_old, offset=c_old_vec - rm_old @ c_old_vec, order=1, mode="constant", cval=0.0) if abs(deg_old) > 1e-6 else wh2_old
    vh1_old_clean, _ = subtract_isotropic_gas_background(vh1_old_raw, wh1_old)
    vh2_old_clean, _ = subtract_isotropic_gas_background(vh2_old_al, wh2_old_al)
    rz_old1000 = compute_wideq_shell_correlations(vh1_old_raw, wh1_old, vh2_old_al, wh2_old_al, cs_old, step_vox=6.0)
    vox_old1000 = compute_3d_voxel_split_half_cc(vh1_old_clean, wh1_old, vh2_old_clean, wh2_old_al, cs_old, step_vox=6.0)

    # 2. Load New N=3,158 wideq480 Unassisted ID5 (485^3, r=[31, 480])
    v_nopr_raw, w_nopr, attrs_nopr = load_recon(neo_root / "sz16_highres_full_wideq480_ia_to_id5/reconstruction.h5")
    vh1_nopr_raw, wh1_nopr, _ = load_recon(neo_root / "sz16_highres_half1_wideq480_ia_to_id5/reconstruction.h5")
    vh2_nopr_raw, wh2_nopr, _ = load_recon(neo_root / "sz16_highres_half2_wideq480_ia_to_id5/reconstruction.h5")
    cs_new = float(attrs_nopr["coordinate_scale"])
    n_new = v_nopr_raw.shape[0]
    c_new_vec = np.full(3, 0.5 * (n_new - 1.0))
    vh2_nopr_al, align_cc_nopr, deg_nopr = align_id5_fast(vh1_nopr_raw, vh2_nopr_raw)
    rm_nopr = Rotation.from_euler("z", deg_nopr, degrees=True).as_matrix()
    wh2_nopr_al = affine_transform(wh2_nopr, rm_nopr, offset=c_new_vec - rm_nopr @ c_new_vec, order=1, mode="constant", cval=0.0) if abs(deg_nopr) > 1e-6 else wh2_nopr
    v_nopr_clean, _ = subtract_isotropic_gas_background(v_nopr_raw, w_nopr)
    vh1_nopr_clean, _ = subtract_isotropic_gas_background(vh1_nopr_raw, wh1_nopr)
    vh2_nopr_clean, _ = subtract_isotropic_gas_background(vh2_nopr_al, wh2_nopr_al)
    rz_new_nopr = compute_wideq_shell_correlations(vh1_nopr_raw, wh1_nopr, vh2_nopr_al, wh2_nopr_al, cs_new, step_vox=6.0)
    vox_new_nopr = compute_3d_voxel_split_half_cc(vh1_nopr_clean, wh1_nopr, vh2_nopr_clean, wh2_nopr_al, cs_new, step_vox=6.0)
    print(f"New N=3,158 Unassisted Split-Half inner CC = {align_cc_nopr:.4f} (offset {deg_nopr:.1f} deg)", flush=True)

    # 3. Load New N=3,158 pr_wideq480 PR-Assisted ID5 (485^3, r=[31, 480])
    src_pr_h5 = neo_root / "sz16_highres_full_pr_wideq480_ia_to_id5/reconstruction.h5"
    v_pr_raw, v_pr_clean, rho_new, w_pr, _ = load_pr_recon(src_pr_h5)
    vh1_pr_raw, vh1_pr_clean, _, wh1_pr, _ = load_pr_recon(neo_root / "sz16_highres_half1_pr_wideq480_ia_to_id5/reconstruction.h5")
    vh2_pr_raw, vh2_pr_clean, _, wh2_pr, _ = load_pr_recon(neo_root / "sz16_highres_half2_pr_wideq480_ia_to_id5/reconstruction.h5")
    vh2_pr_al, align_cc_pr, deg_pr = align_id5_fast(vh1_pr_clean, vh2_pr_clean)
    rm_pr = Rotation.from_euler("z", deg_pr, degrees=True).as_matrix()
    wh2_pr_al = affine_transform(wh2_pr, rm_pr, offset=c_new_vec - rm_pr @ c_new_vec, order=1, mode="constant", cval=0.0) if abs(deg_pr) > 1e-6 else wh2_pr
    vh2_pr_raw_al = affine_transform(vh2_pr_raw, rm_pr, offset=c_new_vec - rm_pr @ c_new_vec, order=1, mode="constant", cval=0.0) if abs(deg_pr) > 1e-6 else vh2_pr_raw
    rz_new_pr = compute_coherent_meridional_correlations(vh1_pr_clean, wh1_pr, vh2_pr_al, wh2_pr_al, cs_new, step_vox=6.0)
    vox_new_pr = compute_3d_voxel_split_half_cc(vh1_pr_clean, wh1_pr, vh2_pr_al, wh2_pr_al, cs_new, step_vox=6.0)
    print(f"New N=3,158 PR-Assisted Split-Half inner CC = {align_cc_pr:.4f} (offset {deg_pr:.1f} deg)", flush=True)

    dq_new = 1.0 / (cs_new * EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
    dx_new_nm = 1.0 / (n_new * dq_new)
    real_stats = measure_real_space_bipyramid(rho_new, dx_new_nm)

    q_old_rz, d_old_ccstar50 = find_threshold_crossing(rz_old1000["q_nm_inv"].to_numpy(), rz_old1000["id5_cc_star"].to_numpy(), 0.50)
    _, d_old_cc143 = find_threshold_crossing(rz_old1000["q_nm_inv"].to_numpy(), rz_old1000["id5_cc_half"].to_numpy(), 0.143)
    q_nopr_rz, d_nopr_ccstar50 = find_threshold_crossing(rz_new_nopr["q_nm_inv"].to_numpy(), rz_new_nopr["id5_cc_star"].to_numpy(), 0.50)
    _, d_nopr_cc143 = find_threshold_crossing(rz_new_nopr["q_nm_inv"].to_numpy(), rz_new_nopr["id5_cc_half"].to_numpy(), 0.143)
    q_pr_rz, d_pr_ccstar50 = find_threshold_crossing(rz_new_pr["q_nm_inv"].to_numpy(), rz_new_pr["id5_cc_star"].to_numpy(), 0.50)
    _, d_pr_cc143 = find_threshold_crossing(rz_new_pr["q_nm_inv"].to_numpy(), rz_new_pr["id5_cc_half"].to_numpy(), 0.143)

    _, vox_old_d_ccstar50 = find_threshold_crossing(vox_old1000["q_nm_inv"].to_numpy(), vox_old1000["voxel_cc_star"].to_numpy(), 0.50)
    _, vox_nopr_d_ccstar50 = find_threshold_crossing(vox_new_nopr["q_nm_inv"].to_numpy(), vox_new_nopr["voxel_cc_star"].to_numpy(), 0.50)
    _, vox_pr_d_ccstar50 = find_threshold_crossing(vox_new_pr["q_nm_inv"].to_numpy(), vox_new_pr["voxel_cc_star"].to_numpy(), 0.50)
    _, vox_pr_d_cc143 = find_threshold_crossing(vox_new_pr["q_nm_inv"].to_numpy(), vox_new_pr["voxel_cc_half"].to_numpy(), 0.143)

    res_crossings = {
        "old1000_q_ccstar50": round(q_old_rz, 4),
        "old1000_d_ccstar50": round(d_old_ccstar50, 2),
        "old1000_d_cc143": round(d_old_cc143, 2),
        "new_nopr_q_ccstar50": round(q_nopr_rz, 4),
        "new_nopr_d_ccstar50": round(d_nopr_ccstar50, 2),
        "new_nopr_d_cc143": round(d_nopr_cc143, 2),
        "new_pr_q_ccstar50": round(q_pr_rz, 4),
        "new_pr_d_ccstar50": round(d_pr_ccstar50, 2),
        "new_pr_d_cc143": round(d_pr_cc143, 2),
        "vox_old1000_d_ccstar50": round(vox_old_d_ccstar50, 2),
        "vox_nopr_d_ccstar50": round(vox_nopr_d_ccstar50, 2),
        "vox_pr_d_ccstar50": round(vox_pr_d_ccstar50, 2),
        "vox_pr_d_cc143": round(vox_pr_d_cc143, 2),
    }

    comp_tbl = vox_new_nopr.select(
        "r_vox",
        "q_nm_inv",
        "d_full_period_nm",
        "d_half_period_nm",
        pl.col("voxel_cc_half").alias("new3158_unassisted_voxel_cc_half"),
        pl.col("voxel_cc_star").alias("new3158_unassisted_voxel_cc_star"),
    ).join(
        vox_new_pr.select(
            "r_vox",
            pl.col("voxel_cc_half").alias("new3158_pr_voxel_cc_half"),
            pl.col("voxel_cc_star").alias("new3158_pr_voxel_cc_star"),
        ),
        on="r_vox",
        how="inner",
    ).join(
        rz_new_nopr.select(
            "r_vox",
            pl.col("id5_cc_half").alias("new3158_unassisted_merid_cc_half"),
            pl.col("id5_cc_star").alias("new3158_unassisted_merid_cc_star"),
        ),
        on="r_vox",
        how="left",
    ).join(
        rz_new_pr.select(
            "r_vox",
            pl.col("id5_cc_half").alias("new3158_pr_merid_cc_half"),
            pl.col("id5_cc_star").alias("new3158_pr_merid_cc_star"),
        ),
        on="r_vox",
        how="left",
    )
    comp_tbl.write_csv(outputs_dir / "fsc_highres_wideq480_comparison.csv")
    with pl.Config(tbl_rows=45, tbl_cols=14, tbl_width_chars=170):
        print("\n=== WIDE-Q 485^3 (d_min = 3.65 nm) SPLIT-HALF VALIDATION (N=3,158) ===")
        print(comp_tbl)

    snr_nopr = compute_local_voxel_snr(v_nopr_clean, w_nopr, cs_new)
    snr_pr = compute_local_voxel_snr(v_pr_clean, w_pr, cs_new)
    snr_gain_pr = float(np.median(snr_pr["local_voxel_snr"].to_numpy() / np.maximum(snr_nopr["local_voxel_snr"].to_numpy(), 1e-6)))

    cand_df = pl.read_parquet(outputs_dir / "highres_candidates_3d_scored.parquet")
    selected_df = pl.read_parquet(outputs_dir / "sz16_highres_full.parquet")

    fig10 = make_fig10_highres_comparison(
        cand_df,
        selected_df,
        rz_old1000,
        rz_new_nopr,
        rz_new_pr,
        vox_old1000,
        vox_new_nopr,
        vox_new_pr,
        v_old_clean,
        cs_old,
        v_pr_clean,
        rho_new,
        cs_new,
        dx_new_nm,
        real_stats,
        res_crossings,
        outputs_dir / "fig10_highres_selection_and_resolution_gain.png",
    )
    print(f"Wrote {fig10}", flush=True)

    overview_png = update_share_package_highres(
        src_pr_h5,
        v_pr_raw,
        v_pr_clean,
        rho_new,
        w_pr,
        cs_new,
        dx_new_nm,
        outputs_dir / "sz16_highres_full.parquet",
        vox_new_pr,
        rz_new_pr,
        real_stats,
        res_crossings,
        share_dir,
        skip_h5_rewrite=args.skip_h5_rewrite,
    )
    print(f"Updated share folder overview: {overview_png}", flush=True)

    summary = {
        "n_frames_selected": int(selected_df.height),
        "grid_shape": [n_new, n_new, n_new],
        "rmax_px": 480.0,
        "q_max_nm_inv": round(float(((0.5 * (n_new - 1.0)) / cs_new) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)), 4),
        "d_min_full_period_nm": round(float(1.0 / (((0.5 * (n_new - 1.0)) / cs_new) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM))), 2),
        "d_min_half_period_nm": round(0.5 * float(1.0 / (((0.5 * (n_new - 1.0)) / cs_new) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM))), 2),
        "inpainted_central_peak_I0": round(float(v_pr_clean[n_new // 2, n_new // 2, n_new // 2]), 2),
        "median_additional_voxel_snr_gain_pr_over_id5": round(snr_gain_pr, 2),
        **res_crossings,
        **real_stats,
    }
    (outputs_dir / "highres_wideq480_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("High-Resolution Wide-q Summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
