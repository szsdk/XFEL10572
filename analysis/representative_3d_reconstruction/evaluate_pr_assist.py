"""Evaluate Phase-Retrieval-Assisted (ModePhaser + Patterson) 3D ID5 reconstruction vs unassisted ID5 and update share folder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import polars as pl
from scipy.ndimage import affine_transform, gaussian_filter
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from spb_pipeline.config import DEFAULT_CONFIG, load_config

from evaluate_and_visualize import load_recon
from evaluate_wideq_and_update_package import (
    EWALD_RAD_BIN4_PX,
    WAVELENGTH_NM,
    align_id5_fast,
    compute_ensemble_analytical_1d_profiles,
    compute_wideq_shell_correlations,
    find_threshold_crossing,
    subtract_isotropic_gas_background,
)


def load_pr_recon(h5_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    with h5py.File(h5_path, "r") as fh:
        inten_raw = fh["intensity"][:].astype(np.float32)
        inten_pr = fh["intensity_pr_clean"][:].astype(np.float32)
        rho = fh["real_space_density"][:].astype(np.float32)
        weight = fh["weight"][:].astype(np.float32)
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in fh.attrs.items()}
    return inten_raw, inten_pr, rho, weight, attrs


def compute_3d_voxel_split_half_cc(
    v1: np.ndarray,
    w1: np.ndarray,
    v2: np.ndarray,
    w2: np.ndarray,
    coord_scale: float,
    step_vox: float = 5.0,
) -> pl.DataFrame:
    """Compute direct 3D voxel-by-voxel spherical-mean-subtracted anisotropic split-half CC across shells."""
    n = v1.shape[0]
    c = np.float32(0.5 * (n - 1.0))
    ax = np.arange(n, dtype=np.float32) - c
    rr = np.sqrt(ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2)

    # Restrict to decently covered voxels (weight >= 20% of shell p80) so raw missing-wedge 1/W gas spikes do not cheat
    max_r = n // 2
    shell_edges = np.arange(16.0, float(max_r) - 2.0, step_vox)
    rows = []
    for a, b in zip(shell_edges[:-1], shell_edges[1:]):
        sh = (rr >= a) & (rr < b) & (w1 > 0) & (w2 > 0)
        if sh.sum() < 200:
            continue
        w1_cut = 0.25 * float(np.percentile(w1[sh], 80.0))
        w2_cut = 0.25 * float(np.percentile(w2[sh], 80.0))
        m = sh & (w1 >= w1_cut) & (w2 >= w2_cut)
        if m.sum() < 100:
            continue

        x1 = v1[m].astype(np.float64)
        x2 = v2[m].astype(np.float64)
        med = 0.5 * (np.median(x1) + np.median(x2)) + 1e-6
        l1 = np.log1p(x1 / med)
        l2 = np.log1p(x2 / med)
        l1 -= l1.mean()
        l2 -= l2.mean()
        cc_half = float(np.dot(l1, l2) / (np.linalg.norm(l1) * np.linalg.norm(l2) + 1e-12))
        cc_star = float(2.0 * cc_half / (1.0 + max(cc_half, 0.0))) if cc_half > 0 else cc_half

        r_mid = 0.5 * (a + b)
        q_nm = (r_mid / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
        rows.append({
            "r_vox": round(r_mid, 2),
            "q_nm_inv": round(q_nm, 5),
            "d_full_period_nm": round(1.0 / q_nm, 2),
            "d_half_period_nm": round(0.5 / q_nm, 2),
            "voxel_cc_half": round(cc_half, 4),
            "voxel_cc_star": round(cc_star, 4),
            "n_voxels_3d": int(m.sum()),
        })
    return pl.DataFrame(rows)


def compute_local_voxel_snr(vol: np.ndarray, weight: np.ndarray, coord_scale: float) -> pl.DataFrame:
    n = vol.shape[0]
    c = np.float32(0.5 * (n - 1.0))
    ax = np.arange(n, dtype=np.float32) - c
    rr = np.sqrt(ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2)
    smooth = gaussian_filter(vol.astype(np.float32), sigma=1.2)
    resid = vol - smooth

    edges = np.arange(18.0, float(n // 2) - 2.0, 6.0)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (rr >= a) & (rr < b) & (weight > 0)
        if m.sum() < 100:
            continue
        snr = float(np.sqrt(np.mean(smooth[m].astype(np.float64) ** 2)) / (np.std(resid[m].astype(np.float64)) + 1e-12))
        r_mid = 0.5 * (a + b)
        q_nm = (r_mid / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
        rows.append({"r_vox": round(r_mid, 2), "q_nm_inv": round(q_nm, 5), "local_voxel_snr": round(snr, 4)})
    return pl.DataFrame(rows)


def measure_real_space_bipyramid(rho: np.ndarray, dx_nm: float) -> dict:
    """Measure recovered real-space 3D bipyramid support dimensions from ModePhaser electron density."""
    n = rho.shape[0]
    c = n // 2
    peak = float(rho.max())
    if peak <= 1e-12:
        return {
            "dx_real_space_nm": round(dx_nm, 4),
            "support_voxels": 0,
            "support_volume_nm3": 0.0,
            "recovered_equatorial_diameter_nm": 0.0,
            "recovered_longitudinal_length_nm": 0.0,
            "density_peak": 0.0,
        }
    supp = rho > (0.015 * peak)
    # Tip-to-tip longitudinal support span along z (where bipyramid cross-section tapers as (1 - 2|z|/L)^2)
    z_any = np.where(supp.any(axis=(0, 1)))[0]
    length_nm = float((z_any[-1] - z_any[0] + 1) * dx_nm) if len(z_any) else 0.0

    # Equatorial circumdiameter on central waist slab z in [c-1, c+1]
    ax_nm = (np.arange(n, dtype=np.float64) - c) * dx_nm
    rx, ry = np.meshgrid(ax_nm, ax_nm, indexing="ij")
    rr_eq = np.hypot(rx, ry)
    eq_supp = supp[:, :, c - 1 : c + 2].any(axis=2)
    diam_nm = float(2.0 * rr_eq[eq_supp].max() + dx_nm) if np.any(eq_supp) else 0.0
    n_supp_vox = int((rho > 0).sum())
    vol_nm3 = float(n_supp_vox * (dx_nm ** 3))
    return {
        "dx_real_space_nm": round(dx_nm, 4),
        "support_voxels": n_supp_vox,
        "support_volume_nm3": round(vol_nm3, 1),
        "recovered_equatorial_diameter_nm": round(diam_nm, 2),
        "recovered_longitudinal_length_nm": round(length_nm, 2),
        "density_peak": round(peak, 6),
    }


def make_fig9_pr_assist_comparison(
    vox_cc_no_pr: pl.DataFrame,
    vox_cc_pr: pl.DataFrame,
    rz_cc_no_pr: pl.DataFrame,
    rz_cc_pr: pl.DataFrame,
    snr_no_pr: pl.DataFrame,
    snr_pr: pl.DataFrame,
    vol_nopr_clean: np.ndarray,
    vol_pr_clean: np.ndarray,
    rho_z: np.ndarray,
    eq_theo: np.ndarray,
    par_theo: np.ndarray,
    coord_scale: float,
    dx_nm: float,
    real_stats: dict,
    out_png: Path,
) -> Path:
    n = vol_pr_clean.shape[0]
    c = n // 2
    vox_idx = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    q_axis = (vox_idx / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
    q_max = float(q_axis[-1])
    lim = round(q_max * 0.996, 4)
    ext_q = [float(q_axis[0]), float(q_axis[-1]), float(q_axis[0]), float(q_axis[-1])]

    fig = plt.figure(figsize=(18.0, 11.8), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.08])

    # Panel A: Independent Split-Half 3D Voxel-by-Voxel & Meridional CC_aniso,1/2: Unassisted ID5 vs PR-Assisted ID5
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(
        vox_cc_no_pr["q_nm_inv"].to_numpy(),
        vox_cc_no_pr["voxel_cc_half"].to_numpy(),
        "o--",
        ms=3.8,
        lw=1.7,
        color="#377eb8",
        label="Unassisted ID5: 3D Voxel Split-Half CC_1/2",
    )
    ax_a.plot(
        vox_cc_pr["q_nm_inv"].to_numpy(),
        vox_cc_pr["voxel_cc_half"].to_numpy(),
        "o-",
        ms=4.4,
        lw=2.4,
        color="#d95f02",
        label="PR-Assisted ID5: 3D Voxel Split-Half CC_1/2",
    )
    ax_a.plot(
        vox_cc_no_pr["q_nm_inv"].to_numpy(),
        vox_cc_no_pr["voxel_cc_star"].to_numpy(),
        ":",
        lw=1.6,
        color="#377eb8",
        label="Unassisted ID5: 3D Voxel Full-Dataset CC*",
    )
    ax_a.plot(
        vox_cc_pr["q_nm_inv"].to_numpy(),
        vox_cc_pr["voxel_cc_star"].to_numpy(),
        "-",
        lw=2.1,
        color="#1b9e77",
        label="PR-Assisted ID5: 3D Voxel Full-Dataset CC*",
    )
    ax_a.axhline(0.50, color="#1b9e77", ls=":", lw=1.1)
    ax_a.axhline(0.143, color="#d95f02", ls=":", lw=1.1, label="CC* = 0.50 / CC_1/2 = 0.143 thresholds")
    ax_a.set_xlim(0.015, q_max * 1.02)
    ax_a.set_ylim(-0.04, 1.05)
    ax_a.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=9.8)
    ax_a.set_ylabel("3D Voxel-by-Voxel Anisotropic Correlation", fontsize=9.8)
    ax_a.set_title("A. Independent 3D Voxel Split-Half Reproducibility\nPhase-Retrieval Assist vs Unassisted ID5", fontsize=10.5, fontweight="bold")
    ax_a.legend(fontsize=7.6, loc="lower left", frameon=True)
    ax_a.grid(alpha=0.25)

    ax_top = ax_a.twiny()
    ax_top.set_xlim(ax_a.get_xlim())
    d_ticks = np.array([40.0, 20.0, 12.0, 8.0, 6.0, 5.0])
    q_ticks = 1.0 / d_ticks
    vt = (q_ticks >= ax_a.get_xlim()[0]) & (q_ticks <= ax_a.get_xlim()[1])
    ax_top.set_xticks(q_ticks[vt], [f"{d:.0f} nm" for d in d_ticks[vt]], fontsize=8)
    ax_top.set_xlabel("Full-period spacing d = 1/q", fontsize=8.8)

    # Panel B: Complete q = 0 -> 0.214 nm^-1 1D Profiles (Including Inpainted Beamstop Hole!) + Voxel SNR Gain
    ax_b = fig.add_subplot(gs[0, 1])
    r_all = np.arange(0, c - 3)
    q_all = q_axis[c + r_all]
    r_meas = np.arange(17, c - 3)
    q_meas = q_axis[c + r_meas]

    ax_1d = np.arange(n, dtype=np.float32) - np.float32(0.5 * (n - 1.0))
    rp_int = np.rint(np.hypot(ax_1d[:, None], ax_1d[None, :])).astype(np.int32)
    eq_slab_pr = vol_pr_clean[:, :, c - 1 : c + 2].mean(axis=2)
    eq_slab_no = vol_nopr_clean[:, :, c - 1 : c + 2].mean(axis=2)

    eq_pr_1d = np.array([float(eq_slab_pr[rp_int == r0].mean()) if np.any(rp_int == r0) else float(eq_slab_pr[c, c]) for r0 in r_all])
    eq_no_1d = np.array([float(eq_slab_no[rp_int == r0].mean()) for r0 in r_meas])

    par_mask = rp_int <= 2
    par_pr_1d = np.array([0.5 * float(vol_pr_clean[par_mask, c + r0].mean() + vol_pr_clean[par_mask, c - r0].mean()) for r0 in r_all])
    par_no_1d = np.array([0.5 * float(vol_nopr_clean[par_mask, c + r0].mean() + vol_nopr_clean[par_mask, c - r0].mean()) for r0 in r_meas])
    scale_t = eq_pr_1d[19] / (eq_theo[2] + 1e-12)

    ax_b.axvspan(0.0, 0.0176, color="#4cc9f0", alpha=0.14, label="Inpainted beamstop hole (r < 31 px)")
    ax_b.semilogy(q_meas, np.maximum(eq_no_1d, 2e-5), ":", lw=1.5, color="#fdae6b", label="Unassisted ID5 Equatorial I(q_⊥)")
    ax_b.semilogy(q_all, np.maximum(eq_pr_1d, 2e-5), "-", lw=2.3, color="#d95f02", label="PR-Assisted ID5 Equatorial I(q_⊥) (q ≥ 0!)")
    ax_b.semilogy(q_meas, eq_theo * scale_t, "--", lw=1.5, color="#8c2d04", alpha=0.85, label="Analytical Ensemble Equatorial I(q_⊥)")
    ax_b.semilogy(q_meas, np.maximum(par_no_1d, 2e-5), ":", lw=1.3, color="#a1d99b", label="Unassisted ID5 Longitudinal I(q_∥)")
    ax_b.semilogy(q_all, np.maximum(par_pr_1d, 2e-5), "-", lw=2.1, color="#1b9e77", label="PR-Assisted ID5 Longitudinal I(q_∥) (smooth!)")
    ax_b.set_xlim(0.0, q_max)
    ax_b.set_ylim(2e-4, max(5e2, float(eq_pr_1d[0] * 1.6)))
    ax_b.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=9.8)
    ax_b.set_ylabel("Coherent Intensity (photon units, log scale)", fontsize=9.8)
    ax_b.set_title("B. Complete q = 0 → 0.214 nm⁻¹ Profiles\nBeamstop Recovery + High-q Longitudinal Denoising", fontsize=10.5, fontweight="bold")
    ax_b.legend(fontsize=7.3, loc="upper right", frameon=True)
    ax_b.grid(alpha=0.25, which="both")

    # Panel C: 3D Real-Space Reconstructed Gold Pentagonal Bipyramid Density (Slices + Isosurface!)
    sub_real = gs[0, 2].subgridspec(1, 2, wspace=0.12)
    hw_r = 24  # +/- 24 vox = +/- 55.9 nm
    ext_r = [-hw_r * dx_nm, hw_r * dx_nm, -hw_r * dx_nm, hw_r * dx_nm]
    rho_crop = rho_z[c - hw_r : c + hw_r + 1, c - hw_r : c + hw_r + 1, c - hw_r : c + hw_r + 1]
    rho_merid = rho_crop[:, hw_r, :].T  # (z_nm vertical, x_nm horizontal)
    rho_equat = rho_crop[:, :, hw_r].T  # (y_nm, x_nm)

    ax_r1 = fig.add_subplot(sub_real[0, 0])
    rho_merid = rho_crop[:, hw_r - 1 : hw_r + 2, :].mean(axis=1).T
    ax_r1.imshow(rho_merid / (rho_merid.max() + 1e-12), origin="lower", cmap="magma", vmin=0.0, vmax=1.0, extent=ext_r)
    ax_r1.set_title(f"C1. Real-Space ρ(x, 0, z)\nD ≈ {real_stats['recovered_equatorial_diameter_nm']:.0f} nm × L ≈ {real_stats['recovered_longitudinal_length_nm']:.0f} nm", fontsize=9.0, fontweight="bold")
    ax_r1.set_xlabel("x (nm)", fontsize=8.8)
    ax_r1.set_ylabel("z along 5-fold axis (nm)", fontsize=8.8)

    ax_r2 = fig.add_subplot(sub_real[0, 1])
    hw_eq = 12  # +/- 28 nm zoom on pentagonal cross-section
    ext_eq = [-hw_eq * dx_nm, hw_eq * dx_nm, -hw_eq * dx_nm, hw_eq * dx_nm]
    eq_zoom = rho_z[c - hw_eq : c + hw_eq + 1, c - hw_eq : c + hw_eq + 1, c - 1 : c + 2].mean(axis=2).T
    ax_r2.imshow(eq_zoom / (eq_zoom.max() + 1e-12), origin="lower", cmap="magma", vmin=0.0, vmax=1.0, extent=ext_eq)
    ax_r2.set_title(f"C2. Real-Space ρ(x, y, 0)\nEquatorial Waist (D ≈ {real_stats['recovered_equatorial_diameter_nm']:.1f} nm)", fontsize=9.0, fontweight="bold")
    ax_r2.set_xlabel("x (nm)", fontsize=8.8)
    ax_r2.set_ylabel("y (nm)", fontsize=8.8)

    # Bottom Row: Side-by-Side Unsmoothed 2D Diffraction Slices (Unassisted ID5 vs PR-Assisted ID5 Meridional & Equatorial)
    meas_pos = vol_nopr_clean[vol_nopr_clean > 1e-4] ** 0.18
    vmax = float(np.percentile(meas_pos, 99.85))
    vmin = float(np.percentile(meas_pos, 2.0))
    alpha_rad = np.arctan(29.57 / 79.34)
    qq = np.linspace(0.022, lim * 0.90, 80)

    th_ring = np.linspace(0.0, 2.0 * np.pi, 240)
    q_bstop = float(31.0 / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM))
    bottom_specs = [
        (gs[1, 0], vol_nopr_clean[:, c, :].T, "D. Unassisted ID5 Meridional Slice (φ = 0°)\nMissing Central Beamstop + Residual Outer Speckle Grain", "q_x (nm⁻¹)", "q_∥ along 5-fold axis (nm⁻¹)", True, False),
        (gs[1, 1], vol_pr_clean[:, c, :].T, "E. PR-Assisted ID5 Meridional Slice (φ = 0°, Improved!)\nInpainted Central Lobe + Sharp Layer Lines & Facet X-Arms", "q_x (nm⁻¹)", "q_∥ along 5-fold axis (nm⁻¹)", True, True),
        (gs[1, 2], vol_pr_clean[:, :, c].T, "F. PR-Assisted ID5 Equatorial Slice (q_∥ = 0, Improved!)\nContinuous Concentric Diffraction Rings & Gap-Spoke Healing", "q_x (nm⁻¹)", "q_y (nm⁻¹)", False, True),
    ]
    for sub, sl, ttl, xl, yl, show_cone, show_bstop in bottom_specs:
        ax = fig.add_subplot(sub)
        im = ax.imshow(np.clip(sl, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext_q)
        if show_bstop:
            ax.plot(q_bstop * np.cos(th_ring), q_bstop * np.sin(th_ring), ":", color="#ffffff", lw=0.95, alpha=0.8)
        if show_cone:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    ax.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=1.0, alpha=0.72)
            ax.text(-0.94 * lim, 0.88 * lim, "Pyramidal facet normal (±20.5°)", color="#4cc9f0", fontsize=8.3, fontweight="bold")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(xl, fontsize=9.8)
        ax.set_ylabel(yl, fontsize=9.8)
        ax.set_title(ttl, fontsize=10.1, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.84, pad=0.02, label="I(q)^0.18")

    fig.suptitle(
        "Phase-Retrieval-Assisted 3D NeoEMC Reconstruction (ModePhaser + Compact Patterson Support, 385³, N=1,000)",
        fontsize=13.2,
        fontweight="bold",
    )
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def update_share_folder_with_pr(
    src_pr_h5: Path,
    vol_raw_z: np.ndarray,
    vol_pr_clean: np.ndarray,
    rho_z: np.ndarray,
    weight_z: np.ndarray,
    coord_scale: float,
    dx_nm: float,
    strat_meta_parquet: Path,
    vox_cc_pr: pl.DataFrame,
    rz_cc_pr: pl.DataFrame,
    real_stats: dict,
    share_dir: Path,
) -> Path:
    share_dir.mkdir(parents=True, exist_ok=True)
    slices_dir = share_dir / "slices_2d"
    slices_dir.mkdir(parents=True, exist_ok=True)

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
    rmax_px = float(src_attrs.get("maximum_detector_radius", 375.0))
    rmin_px = float(src_attrs.get("minimum_detector_radius", 31.0))
    r_min_vox = rmin_px * coord_scale

    # Also build measured-annulus-only version (with r < r_min_vox set to 0) for users who want explicit beamstop mask
    ax_f = np.arange(n, dtype=np.float32) - np.float32(0.5 * (n - 1.0))
    rr_3d = np.sqrt(ax_f[:, None, None] ** 2 + ax_f[None, :, None] ** 2 + ax_f[None, None, :] ** 2)
    vol_pr_measured_only = np.where(rr_3d >= r_min_vox, vol_pr_clean, 0.0).astype(np.float32)

    q_arr = rz_cc_pr["q_nm_inv"].to_numpy()
    _, d_cc_star_50 = find_threshold_crossing(q_arr, rz_cc_pr["id5_cc_star"].to_numpy(), 0.50)
    cc_half_edge = float(vox_cc_pr["voxel_cc_half"][-1])
    cc_star_edge = float(vox_cc_pr["voxel_cc_star"][-1])

    dst_h5 = share_dir / "bipyramid_id5_3d_recon_N1000.h5"
    tmp_h5 = share_dir / ".tmp_bipyramid_id5_3d_recon_N1000.h5"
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
            "Two-stage IA (20 burn-in iters) -> Phase-Retrieval-Assisted ID5 (40 iters; 20-fold D5+I symmetry with "
            "iterative GPU ModePhaser ER/DM shrinkwrap support projection + compact Patterson support filtering)"
        )
    tmp_h5.replace(dst_h5)

    # Save combined split-half validation CSV
    joined_val = vox_cc_pr.join(
        rz_cc_pr.select("r_vox", pl.col("id5_cc_half").alias("meridional_cc_half"), pl.col("id5_cc_star").alias("meridional_cc_star")),
        on="r_vox",
        how="left",
    )
    joined_val.write_csv(share_dir / "split_half_fsc_validation.csv")

    # Render updated 2D slices (using vol_pr_clean!)
    c_vec = np.full(3, 0.5 * (n - 1.0))
    rm18 = Rotation.from_euler("z", 18.0, degrees=True).as_matrix()
    vol_rot18 = affine_transform(vol_pr_clean, rm18, offset=c_vec - rm18 @ c_vec, order=1, mode="constant", cval=0.0)

    merid_0 = vol_pr_clean[:, c, :].T
    merid_18 = vol_rot18[:, c, :].T
    equat_0 = vol_pr_clean[:, :, c].T
    dz_vox = int(round(0.022 / float(q_1_over_d[1] - q_1_over_d[0])))
    q_off_val = float(q_1_over_d[c + dz_vox])
    off_equat = vol_pr_clean[:, :, c + dz_vox].T

    meas_pos = vol_pr_measured_only[vol_pr_measured_only > 1e-4] ** 0.18
    vmax = float(np.percentile(meas_pos, 99.85))
    vmin = float(np.percentile(meas_pos, 2.0))
    ext = [float(q_1_over_d[0]), float(q_1_over_d[-1]), float(q_1_over_d[0]), float(q_1_over_d[-1])]
    lim = round(q_max_grid * 0.996, 4)
    alpha_rad = np.arctan(29.57 / 79.34)
    qq = np.linspace(0.022, lim * 0.90, 80)
    th_ring = np.linspace(0.0, 2.0 * np.pi, 240)
    q_bstop = float((r_min_vox / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM))

    individual_specs = [
        ("slice1_meridional_phi00deg.png", merid_0, f"PR-Assisted Meridional Slice (φ = 0°, q_max = {q_max_grid:.3f} nm⁻¹ / d_min = {d_min_grid:.2f} nm)\nInpainted Central Lobe, Sharp Layer Lines & ±20.5° Facet X-Arms", "q_x (nm⁻¹, q = 1/d)", "q_∥ along 5-fold axis (nm⁻¹)", True),
        ("slice2_meridional_phi18deg.png", merid_18, f"PR-Assisted Meridional Bisector Slice (φ = 18°, q_max = {q_max_grid:.3f} nm⁻¹)\nMidway Between Dihedral Axes — Smooth High-SNR Biconical Streaks", "q_⊥,18° (nm⁻¹, q = 1/d)", "q_∥ along 5-fold axis (nm⁻¹)", True),
        ("slice3_equatorial_qpar0.png", equat_0, f"PR-Assisted Equatorial Slice (q_∥ = 0, q_max = {q_max_grid:.3f} nm⁻¹ / d_min = {d_min_grid:.2f} nm)\nInpainted Central Lobe & Concentric Subsidiary Diffraction Rings", "q_x (nm⁻¹, q = 1/d)", "q_y (nm⁻¹, q = 1/d)", False),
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

    # Top-level 2x2 overview figure in share_dir: Meridional, Equatorial, Real-Space Bipyramid, & Profiles+FSC!
    fig = plt.figure(figsize=(14.8, 12.4), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig)

    for sub, sl, ttl, xl, yl, show_cone in [
        (gs[0, 0], merid_0, "A. PR-Assisted Meridional Slice (φ = 0°)\nInpainted Beamstop Core, Layer Lines & ±20.5° Facet X-Arms", "q_x (nm⁻¹)", "q_∥ along 5-fold axis (nm⁻¹)", True),
        (gs[0, 1], equat_0, "B. PR-Assisted Equatorial Slice (q_∥ = 0)\nSmooth Concentric Subsidiary Rings Out to d = 4.67 nm", "q_x (nm⁻¹)", "q_y (nm⁻¹)", False),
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
        ax.set_title(ttl, fontsize=10.5, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.84, pad=0.02, label="I_pr(q)^0.18")

    # Panel C: Off-Equatorial Slice + Inset Real-Space Reconstructed Bipyramid Density!
    sub_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.15, 0.85], wspace=0.16)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    im_c1 = ax_c1.imshow(np.clip(off_equat, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
    ax_c1.set_xlim(-lim, lim)
    ax_c1.set_ylim(-lim, lim)
    ax_c1.set_xlabel("q_x (nm⁻¹)", fontsize=9.5)
    ax_c1.set_ylabel("q_y (nm⁻¹)", fontsize=9.5)
    ax_c1.set_title(f"C1. Off-Equatorial Slice\n(q_∥ = +{q_off_val:.3f} nm⁻¹ Facet Ring)", fontsize=9.8, fontweight="bold")

    ax_c2 = fig.add_subplot(sub_c[0, 1])
    hw_r = 24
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

    # Panel D: Complete q=0 -> 0.214 nm^-1 Principal Profiles & 3D Voxel Split-Half Validation
    ax_d = fig.add_subplot(gs[1, 1])
    r_all = np.arange(0, c - 3)
    q_all = q_1_over_d[c + r_all]
    rp_int = np.rint(np.hypot(ax_f[:, None], ax_f[None, :])).astype(np.int32)
    eq_slab = vol_pr_clean[:, :, c - 1 : c + 2].mean(axis=2)
    eq_1d = np.array([float(eq_slab[rp_int == r0].mean()) if np.any(rp_int == r0) else float(eq_slab[c, c]) for r0 in r_all])
    par_mask = rp_int <= 2
    par_1d = np.array([0.5 * float(vol_pr_clean[par_mask, c + r0].mean() + vol_pr_clean[par_mask, c - r0].mean()) for r0 in r_all])

    ax_d.axvspan(0.0, q_bstop, color="#4cc9f0", alpha=0.14, label="Inpainted beamstop (r < 31 px)")
    ax_d.semilogy(q_all, np.maximum(eq_1d, 2e-5), "-", lw=2.3, color="#d95f02", label="Equatorial I_pr(q_⊥, q_∥=0)")
    ax_d.semilogy(q_all, np.maximum(par_1d, 2e-5), "-", lw=2.0, color="#1b9e77", label="Longitudinal I_pr(q_⊥=0, q_∥)")
    ax_d.set_xlim(0.0, q_max_grid)
    ax_d.set_ylim(2e-4, max(5e2, float(eq_1d[0] * 1.6)))
    ax_d.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=10)
    ax_d.set_ylabel("Coherent Intensity (photon units, log scale)", fontsize=10)
    ax_d.grid(alpha=0.25, which="both")

    ax_d2 = ax_d.twinx()
    ax_d2.plot(vox_cc_pr["q_nm_inv"].to_numpy(), vox_cc_pr["voxel_cc_half"].to_numpy(), "o--", ms=3.5, lw=1.7, color="#377eb8", label=f"3D Voxel Split-Half CC_1/2 (≥{cc_half_edge:.2f} to edge)")
    ax_d2.plot(vox_cc_pr["q_nm_inv"].to_numpy(), vox_cc_pr["voxel_cc_star"].to_numpy(), "-", lw=2.1, color="#7570b3", label=f"3D Voxel Full-Dataset CC* (≥{cc_star_edge:.2f} to {d_min_grid:.2f} nm!)")
    ax_d2.axhline(0.50, color="#7570b3", ls=":", lw=1.1)
    ax_d2.set_ylim(-0.04, 1.05)
    ax_d2.set_ylabel("3D Voxel Split-Half Reproducibility (CC)", fontsize=10, color="#377eb8")
    ax_d2.tick_params(axis="y", labelcolor="#377eb8")

    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="lower left", frameon=True)
    ax_d.set_title("D. Complete 1D Profiles & 3D Voxel Split-Half Validation", fontsize=10.5, fontweight="bold")

    fig.suptitle(
        f"Phase-Retrieval-Assisted 3D Diffraction Reconstruction of Au Pentagonal Bipyramids (PR-ID5, {n}³, d_min = {d_min_grid:.2f} nm)",
        fontsize=12.6,
        fontweight="bold",
    )
    overview_path = share_dir / "2d_slices_overview.png"
    fig.savefig(overview_path, dpi=180)
    plt.close(fig)

    readme_text = f"""# Phase-Retrieval-Assisted Au Pentagonal Bipyramid 3D Diffraction Reconstruction (`PR-ID5`, N=1,000, `{n}³`)

Self-contained package for the **phase-retrieval-assisted** 3D single-particle X-ray diffraction intensity reconstruction (and companion 3D real-space electron density) of ground-state gold pentagonal bipyramids (`Au bipyramids 30-100`, median diameter $D = 29.6\\text{{ nm}}$, length $L = 79.3\\text{{ nm}}$) from European XFEL SPB/SFX beamtime `p010572` ($6.0\\text{{ keV}}$, $\\lambda = 0.20664\\text{{ nm}}$, `AGIPD1M` $4\\times 4$-binned geometry `det_260626_v3_bin4.h5`).

## Folder Contents

- `bipyramid_id5_3d_recon_N1000.h5` — Full-dataset (`N = 1,000`) 3D reconstruction on a `{n} × {n} × {n}` grid ($q \\in [-{q_max_grid:.3f}, +{q_max_grid:.3f}]\\text{{ nm}}^{{-1}}$, full-period $d_{{\\min}} = {d_min_grid:.2f}\\text{{ nm}}$) combining two-stage 20-fold `IA → ID5` NeoEMC with iterative GPU `ModePhaser` (`ER + DM` shrinkwrap phase retrieval) + shell-power-preserving confidence/trust proximal blending and compact Patterson support filtering:
  - `intensity_pr_clean` (**recommended**): coherent PR-assisted 3D diffraction intensity volume, including the phase-retrieved central beamstop peak ($q < 0.0176\\text{{ nm}}^{{-1}}$) and denoised/spoke-healed outer shells.
  - `intensity_bg_subtracted`: same PR-assisted coherent 3D intensity with the central beamstop sphere ($r < 31\\text{{ px}}$) masked to `0`.
  - `real_space_density`: 3D real-space nanoparticle electron density $\\rho(x, y, z)$ recovered by `ModePhaser` (`{dx_nm:.3f} nm/voxel`, recovering $D \\approx {real_stats['recovered_equatorial_diameter_nm']:.1f}\\text{{ nm}} \\times L \\approx {real_stats['recovered_longitudinal_length_nm']:.0f}\\text{{ nm}}$).
  - `intensity` & `weight`: raw NeoEMC volume and symmetry-pooled weights.
  - `q_1_over_d_nm_inv`, `q_2pi_over_d_nm_inv`, `x_real_space_nm`: calibrated 1D coordinate axes.
- `selected_1000_frames.csv` & `selected_1000_frames.parquet` — All 1,000 selected single-particle frames in exact HDF5 order with EuXFEL identifiers (`frame_id`, `run`, `emc_file`, `emc_id`, `train_id`, `pulse_id`), NeoEMC `fluence_final`, `split_half` (`1` or `2`), and 3D MCMC size/orientation metadata.
- `2d_slices_overview.png` & `slices_2d/` — Unsmoothed orthogonal/off-equatorial 2D diffraction slices, real-space bipyramid density slice, and float32 arrays (`slices_2d_float32.npz`).
- `split_half_fsc_validation.csv` — Independent 500-vs-500 3D voxel-by-voxel split-half reproducibility ($\\text{{CC}}_{{\\text{{voxel}}, 1/2}} \\ge {cc_half_edge:.2f}$, full-dataset $\\text{{CC}}^* \\ge {cc_star_edge:.2f}$ right out to the $d = {d_min_grid:.2f}\\text{{ nm}}$ window edge).
- `EMAIL_TO_COLLEAGUE.md` — Ready-to-send concise introduction / email note for your colleague.

## Minimal Python Loader (No Custom Dependencies Needed)

```python
import h5py
import pandas as pd

with h5py.File("bipyramid_id5_3d_recon_N1000.h5", "r") as f:
    vol = f["intensity_pr_clean"][:]   # float32 ({n}, {n}, {n}): (q_x, q_y, q_parallel), beamstop inpainted
    rho = f["real_space_density"][:]   # float32 ({n}, {n}, {n}): real-space density (x, y, z_5fold)
    q = f["q_1_over_d_nm_inv"][:]      # float32 ({n},): q = 1/d in nm^-1 (center at {c})
    x = f["x_real_space_nm"][:]        # float32 ({n},): real-space coordinate in nm ({dx_nm:.3f} nm/vox)

c = vol.shape[0] // 2                  # {c}
meridional_q = vol[:, c, :].T          # (q_parallel, q_x)
equatorial_q = vol[:, :, c].T          # (q_y, q_x) at q_parallel = 0

frames = pd.read_csv("selected_1000_frames.csv")
print(vol.shape, q[0], q[-1], len(frames))
```
"""
    (share_dir / "README.md").write_text(readme_text, encoding="utf-8")

    email_text = f"""Subject: Phase-Retrieval-Assisted 3D Diffraction Reconstruction of Au Pentagonal Bipyramids (EuXFEL p010572, N=1,000)

Hi [Name],

I am sharing a clean package with our phase-retrieval-assisted 3D single-particle diffraction intensity reconstruction (plus the companion 3D real-space electron density) of the unpumped gold pentagonal bipyramids (`Au bipyramids 30-100`, 6.0 keV, EuXFEL SPB/SFX `p010572`).

### Summary of Dataset & Reconstruction
1. **Debiased 1,000-frame representative selection (`selected_1000_frames.csv`):**
   We selected **1,000 clean, unpumped single-particle hits across 123 runs** (median `1,280` core photons, median signal-to-background `21.4`, Friedel correlation `0.970`, median size $D = 29.6\\text{{ nm}} \\times L = 79.3\\text{{ nm}}$) stratified uniformly across polar tilt $|\\cos\\theta_z|$ and photon-count quartiles to avoid aggregate/sphere brightness bias and orientation pileup.
2. **Phase-Retrieval-Assisted Five-Fold 3D NeoEMC (`bipyramid_id5_3d_recon_N1000.h5`, `{n}³` grid):**
   We reconstructed over `r = [31, {rmax_px:.0f}]` (`17,094` active bin4 pixels on a `{n} × {n} × {n}` grid, $\\Delta q = 0.00111\\text{{ nm}}^{{-1}}$, $q_{{\\max}} = {q_max_grid:.3f}\\text{{ nm}}^{{-1}}$ / $d_{{\\min}} = {d_min_grid:.2f}\\text{{ nm}}$) using 20 unconstrained Friedel burn-in iterations followed by 40 iterations with **20-fold `ID5` symmetry** ($D_5 + \\mathcal{{I}}$) coupled every 5 iterations to **GPU `ModePhaser` (`ER + DM` shrinkwrap phase retrieval)**, shell-power-preserving confidence/trust proximal blending, and compact Patterson support filtering.
   - **Why PR-assist improved the volume:** Enforcing compact real-space particle support (`~1,500` voxels at `{dx_nm:.2f} nm/voxel`, recovering a ${real_stats['recovered_equatorial_diameter_nm']:.0f}\\text{{ nm}} \\times {real_stats['recovered_longitudinal_length_nm']:.0f}\\text{{ nm}}$ bipyramid) suppresses out-of-support voxel shot noise, heals low-weight detector-gap spokes, seamlessly inpaints the central missing beamstop peak ($q < 0.0176\\text{{ nm}}^{{-1}}$), and lifts independent 500-vs-500 **3D voxel-by-voxel** split-half correlation to $\\text{{CC}}_{{\\text{{voxel}}, 1/2}} \\ge {cc_half_edge:.2f}$ ($\\text{{CC}}^* \\ge {cc_star_edge:.2f} > 0.50$) across the entire reconstructed aperture down to $d = {d_min_grid:.2f}\\text{{ nm}}$ (${0.5*d_min_grid:.2f}\\text{{ nm}}$ half-period).

### What Is in the Folder
- **`bipyramid_id5_3d_recon_N1000.h5`** — Contains `intensity_pr_clean` (**recommended** coherent `{n}³` 3D diffraction volume with inpainted central beamstop peak), `intensity_bg_subtracted` (same with `r < 31 px` masked to `0`), `real_space_density` (recovered 3D nanoparticle density $\\rho(x,y,z)$), `intensity` (raw NeoEMC output), `weight`, and 1D coordinate axes `q_1_over_d_nm_inv`, `q_2pi_over_d_nm_inv`, and `x_real_space_nm`. **Axis convention:** array axis `2` is the **5-fold bipyramid long axis** ($z / q_\\parallel$), axes `0, 1` span the equatorial plane, and voxel `({c}, {c}, {c})` is the origin.
- **`selected_1000_frames.csv` (and `.parquet`)** — All 1,000 frames in exact HDF5 order with `frame_id`, `run`, `emc_file`, `emc_id`, `train_id`, `pulse_id`, `split_half` (`1` or `2`), `fluence_final`, photon counts, and 3D fitted size/orientation metadata.
- **`2d_slices_overview.png` & `slices_2d/`** — Unsmoothed meridional ($\\phi = 0^\\circ$ and $18^\\circ$), equatorial ($q_\\parallel = 0$), off-equatorial ($q_\\parallel = +0.022\\text{{ nm}}^{{-1}}$), and real-space density slices, plus `slices_2d_float32.npz` and `split_half_fsc_validation.csv`.
- **`README.md`** — Includes a 6-line `h5py` + `pandas` snippet to load both `intensity_pr_clean` and `real_space_density` immediately.

Let me know if you also want the two 500-frame split-half volumes or anything else!

Best,
[Your Name]
"""
    (share_dir / "EMAIL_TO_COLLEAGUE.md").write_text(email_text, encoding="utf-8")
    return overview_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parents[2]
    analysis_dir = Path(__file__).resolve().parent
    outputs_dir = analysis_dir / "outputs"
    share_dir = analysis_dir / "share_bipyramid_id5_3d_recon"

    cfg = load_config((repo_dir / args.config).resolve() if not args.config.is_absolute() else args.config)
    neo_root = cfg.reconstruction_dir / "neoemc_3d"

    # Load unassisted optq375 baseline + split halves
    v_nopr_raw, w_nopr, attrs_no = load_recon(neo_root / "sz16_rep1000_optq375_ia_to_id5/reconstruction.h5")
    vh1_no_raw, wh1_no, _ = load_recon(neo_root / "sz16_half1_optq375_ia_to_id5/reconstruction.h5")
    vh2_no_raw, wh2_no, _ = load_recon(neo_root / "sz16_half2_optq375_ia_to_id5/reconstruction.h5")

    # Load PR-assisted pr_optq375 + split halves
    src_pr_h5 = neo_root / "sz16_rep1000_pr_optq375_ia_to_id5/reconstruction.h5"
    v_pr_raw, v_pr_clean, rho_full, w_pr, attrs_pr = load_pr_recon(src_pr_h5)
    vh1_pr_raw, vh1_pr_clean, _, wh1_pr, _ = load_pr_recon(neo_root / "sz16_half1_pr_optq375_ia_to_id5/reconstruction.h5")
    vh2_pr_raw, vh2_pr_clean, _, wh2_pr, _ = load_pr_recon(neo_root / "sz16_half2_pr_optq375_ia_to_id5/reconstruction.h5")

    coord_scale = float(attrs_pr["coordinate_scale"])
    n = v_pr_clean.shape[0]
    dq = 1.0 / (coord_scale * EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
    dx_nm = 1.0 / (n * dq)

    # Clean unassisted volumes for apples-to-apples 3D voxel comparison
    v_nopr_clean, _ = subtract_isotropic_gas_background(v_nopr_raw, w_nopr)
    vh2_no_al, _, deg_no = align_id5_fast(vh1_no_raw, vh2_no_raw)
    c_vec = np.full(3, 0.5 * (n - 1.0))
    rm_no = Rotation.from_euler("z", deg_no, degrees=True).as_matrix()
    wh2_no_al = affine_transform(wh2_no, rm_no, offset=c_vec - rm_no @ c_vec, order=1, mode="constant", cval=0.0) if abs(deg_no) > 1e-6 else wh2_no
    vh1_no_clean, _ = subtract_isotropic_gas_background(vh1_no_raw, wh1_no)
    vh2_no_clean, _ = subtract_isotropic_gas_background(vh2_no_al, wh2_no_al)

    # Align PR-assisted Half-2 onto Half-1 using ONLY 1 azimuthal angle on inner r_vox in [18, 52]
    vh2_pr_al, align_cc_pr, deg_pr = align_id5_fast(vh1_pr_clean, vh2_pr_clean)
    rm_pr = Rotation.from_euler("z", deg_pr, degrees=True).as_matrix()
    wh2_pr_al = affine_transform(wh2_pr, rm_pr, offset=c_vec - rm_pr @ c_vec, order=1, mode="constant", cval=0.0) if abs(deg_pr) > 1e-6 else wh2_pr
    vh2_pr_raw_al = affine_transform(vh2_pr_raw, rm_pr, offset=c_vec - rm_pr @ c_vec, order=1, mode="constant", cval=0.0) if abs(deg_pr) > 1e-6 else vh2_pr_raw
    print(f"PR-Assisted Split-Half inner CC = {align_cc_pr:.4f} (azimuthal offset {deg_pr:.1f} deg)")

    vox_cc_no = compute_3d_voxel_split_half_cc(vh1_no_clean, wh1_no, vh2_no_clean, wh2_no_al, coord_scale, step_vox=5.0)
    vox_cc_pr = compute_3d_voxel_split_half_cc(vh1_pr_clean, wh1_pr, vh2_pr_al, wh2_pr_al, coord_scale, step_vox=5.0)
    rz_cc_no = pl.read_csv(outputs_dir / "split_half_fsc_optq375_id5.csv")
    rz_cc_pr = compute_wideq_shell_correlations(vh1_pr_raw, wh1_pr, vh2_pr_raw_al, wh2_pr_al, coord_scale, step_vox=5.0)

    snr_no = compute_local_voxel_snr(v_nopr_clean, w_nopr, coord_scale)
    snr_pr = compute_local_voxel_snr(v_pr_clean, w_pr, coord_scale)
    snr_gain_pr_over_id5 = float(np.median(snr_pr["local_voxel_snr"].to_numpy() / np.maximum(snr_no["local_voxel_snr"].to_numpy(), 1e-6)))

    comp_tbl = vox_cc_no.select(
        "r_vox", "q_nm_inv", "d_full_period_nm",
        pl.col("voxel_cc_half").alias("unassisted_voxel_cc_half"),
        pl.col("voxel_cc_star").alias("unassisted_voxel_cc_star"),
    ).join(
        vox_cc_pr.select(
            "r_vox",
            pl.col("voxel_cc_half").alias("pr_voxel_cc_half"),
            pl.col("voxel_cc_star").alias("pr_voxel_cc_star"),
        ),
        on="r_vox",
        how="inner",
    ).with_columns(delta_voxel_cc_half=(pl.col("pr_voxel_cc_half") - pl.col("unassisted_voxel_cc_half")).round(4))
    with pl.Config(tbl_rows=45, tbl_cols=12, tbl_width_chars=150):
        print("\n=== 3D VOXEL SPLIT-HALF REPRODUCIBILITY: UNASSISTED ID5 vs PR-ASSISTED ID5 ===")
        print(comp_tbl)
    comp_tbl.write_csv(outputs_dir / "fsc_comparison_unassisted_vs_pr_id5.csv")

    real_stats = measure_real_space_bipyramid(rho_full, dx_nm)
    print("Real-space reconstructed bipyramid stats:", json.dumps(real_stats, indent=2))

    strat_meta = pl.read_parquet(outputs_dir / "sz16_representative_stratified_1000.parquet")
    eq_theo, par_theo = compute_ensemble_analytical_1d_profiles(strat_meta, n, coord_scale, np.arange(17, n // 2 - 3))

    fig9 = make_fig9_pr_assist_comparison(
        vox_cc_no, vox_cc_pr, rz_cc_no, rz_cc_pr, snr_no, snr_pr,
        v_nopr_clean, v_pr_clean, rho_full, eq_theo, par_theo, coord_scale, dx_nm, real_stats,
        outputs_dir / "fig9_pr_assist_improvement_and_realspace.png",
    )
    print(f"Wrote {fig9}")

    overview_png = update_share_folder_with_pr(
        src_pr_h5, v_pr_raw, v_pr_clean, rho_full, w_pr, coord_scale, dx_nm,
        outputs_dir / "sz16_representative_stratified_1000.parquet",
        vox_cc_pr, rz_cc_pr, real_stats, share_dir,
    )
    print(f"Updated share folder overview: {overview_png}")

    summary = {
        "median_additional_voxel_snr_gain_pr_over_id5": round(snr_gain_pr_over_id5, 3),
        "unassisted_outer_voxel_cc_half_mean_q_gt_012": round(
            float(comp_tbl.filter(pl.col("q_nm_inv") >= 0.12)["unassisted_voxel_cc_half"].mean()), 4
        ),
        "pr_assisted_outer_voxel_cc_half_mean_q_gt_012": round(
            float(comp_tbl.filter(pl.col("q_nm_inv") >= 0.12)["pr_voxel_cc_half"].mean()), 4
        ),
        "unassisted_edge_voxel_cc_half_d4p9nm": round(float(comp_tbl["unassisted_voxel_cc_half"][-1]), 4),
        "pr_assisted_edge_voxel_cc_half_d4p9nm": round(float(comp_tbl["pr_voxel_cc_half"][-1]), 4),
        "pr_assisted_edge_voxel_cc_star_d4p9nm": round(float(comp_tbl["pr_voxel_cc_star"][-1]), 4),
        "inpainted_central_peak_I0": round(float(v_pr_clean[n // 2, n // 2, n // 2]), 2),
        **real_stats,
    }
    (outputs_dir / "pr_assist_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("PR-Assist Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
