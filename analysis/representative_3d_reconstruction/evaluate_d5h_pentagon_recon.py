"""Evaluate the coupled True-D5h Pentagonal Uniform-Density PR-Assisted 3D NeoEMC reconstruction
(sz16_highres_*_d5h_udpr_wideq480_ia_to_id5), render fig13_d5h_pentagon_3d_diffraction_and_object.png,
and update the HDF5 + 2D slice plots in share_bipyramid_id5_3d_recon/ (leaving EMAIL_TO_COLLEAGUE.md untouched)."""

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
from scipy.ndimage import affine_transform, binary_erosion, gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation

from spb_pipeline.config import DEFAULT_CONFIG, load_config

from evaluate_highres_and_update_package import compute_coherent_meridional_correlations
from evaluate_pr_assist import (
    compute_3d_voxel_split_half_cc,
    compute_local_voxel_snr,
    load_pr_recon,
)
from evaluate_uniform_density_and_update_package import (
    compute_real_space_uniformity_stats,
)
from evaluate_wideq_and_update_package import (
    EWALD_RAD_BIN4_PX,
    WAVELENGTH_NM,
    align_id5_fast,
    find_threshold_crossing,
)


def measure_equatorial_pentagon_contour(rho: np.ndarray, dx_nm: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """Extract normalized equatorial slice rho(x,y,0)/rho_bulk and 0.5-contour radius R(phi)."""
    n = rho.shape[0]
    c = (n - 1) / 2.0
    ic = n // 2
    eq = rho[:, :, ic].astype(np.float64)
    pos = rho[rho > 0.5 * rho.max()]
    med = float(np.median(pos)) if len(pos) else 1.0
    eq_norm = eq / (med + 1e-12)

    th = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    rg = np.linspace(2.0, 13.5, 461)
    rc = np.zeros_like(th)
    for i, t in enumerate(th):
        pr = map_coordinates(eq_norm, np.vstack([c + rg * np.cos(t), c + rg * np.sin(t)]), order=1)
        idx = np.where(pr >= 0.5)[0]
        rc[i] = rg[idx[-1]] * dx_nm if len(idx) else 0.0

    r_mean = float(np.mean(rc)) + 1e-12
    m5_rel = float(2.0 * np.abs(np.mean(rc * np.exp(-1j * 5 * th))) / r_mean)
    m10_rel = float(2.0 * np.abs(np.mean(rc * np.exp(-1j * 10 * th))) / r_mean)
    info = {
        "equatorial_mean_radius_nm": round(r_mean, 2),
        "equatorial_min_apothem_nm": round(float(rc.min()), 2),
        "equatorial_max_vertex_nm": round(float(rc.max()), 2),
        "equatorial_circumdiameter_nm": round(2.0 * float(rc.max()), 2),
        "pentagon_m5_modulation_pct": round(100.0 * m5_rel, 2),
        "decagon_m10_modulation_pct": round(100.0 * m10_rel, 2),
    }
    return eq_norm, rc, info


def compute_shell_normalized_equatorial(vol_clean: np.ndarray, r_min_vox: float, r_max_vox: float) -> np.ndarray:
    """Divide equatorial slab I(qx, qy, 0) by its azimuthal ring average <I(q_perp)>_phi."""
    n = vol_clean.shape[0]
    c = n // 2
    eq_slab = vol_clean[:, :, c - 2 : c + 3].mean(axis=2)
    ax_f = np.arange(n, dtype=np.float32) - np.float32(0.5 * (n - 1.0))
    rp_2d = np.hypot(ax_f[:, None], ax_f[None, :])
    rp_i = np.rint(rp_2d).astype(np.int32)
    rad_mean = np.ones(rp_i.max() + 1, dtype=np.float64)
    for r0 in range(rp_i.max() + 1):
        m = rp_i == r0
        if np.any(m):
            rad_mean[r0] = max(float(np.mean(eq_slab[m])), 1e-12)
    ratio = gaussian_filter((eq_slab / rad_mean[rp_i]).astype(np.float32), sigma=1.1)
    ratio[rp_2d < (r_min_vox + 0.5)] = 1.0
    ratio[rp_2d > (r_max_vox - 4.0)] = 1.0
    return ratio


def make_fig13_d5h_diffraction_and_object(
    vol_d5h_clean: np.ndarray,
    vol_prev_ud_clean: np.ndarray,
    rho_d5h_full: np.ndarray,
    stats_d5h: dict,
    pent_info: dict,
    eq_norm: np.ndarray,
    rc_pent: np.ndarray,
    comp_tbl: pl.DataFrame,
    res_crossings: dict,
    coord_scale: float,
    dx_nm: float,
    out_png: Path,
) -> Path:
    n = vol_d5h_clean.shape[0]
    c = n // 2
    vox_idx = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    q_axis = ((vox_idx / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)).astype(np.float32)
    q_max = float(q_axis[-1])
    d_min = 1.0 / q_max
    lim = round(q_max * 0.996, 4)
    ext_q = [float(q_axis[0]), float(q_axis[-1]), float(q_axis[0]), float(q_axis[-1])]

    r_min_vox = 31.0 * coord_scale
    r_max_vox = min(480.0 * coord_scale, 0.5 * (n - 1.0) - 0.5)
    ax_f = np.arange(n, dtype=np.float32) - np.float32(0.5 * (n - 1.0))
    rr_3d = np.sqrt(ax_f[:, None, None] ** 2 + ax_f[None, :, None] ** 2 + ax_f[None, None, :] ** 2)
    meas_pos = vol_d5h_clean[(rr_3d >= r_min_vox) & (vol_d5h_clean > 1e-5)] ** 0.18
    vmax = float(np.percentile(meas_pos, 99.88))
    vmin = float(np.percentile(meas_pos, 2.0))

    merid_0 = vol_d5h_clean[:, c, :].T
    equat_0 = vol_d5h_clean[:, :, c].T
    dz_vox = int(round(0.022 / float(q_axis[1] - q_axis[0])))
    q_off_val = float(q_axis[c + dz_vox])
    off_equat = vol_d5h_clean[:, :, c + dz_vox].T
    eq_aniso = compute_shell_normalized_equatorial(vol_d5h_clean, r_min_vox, r_max_vox)

    alpha_rad = np.arctan(29.57 / 79.34)
    qq = np.linspace(0.022, lim * 0.92, 90)
    th_ring = np.linspace(0.0, 2.0 * np.pi, 240)
    q_bstop = float(31.0 / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM))

    fig = plt.figure(figsize=(18.8, 12.2), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.02, 1.0])

    # Panel A: New 3D Diffraction Intensity — Meridional Slice (phi = 0 deg, 483^3, d_min = 3.66 nm)
    ax_a = fig.add_subplot(gs[0, 0])
    im_a = ax_a.imshow(np.clip(merid_0, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext_q)
    ax_a.plot(q_bstop * np.cos(th_ring), q_bstop * np.sin(th_ring), ":", color="#ffffff", lw=0.95, alpha=0.82)
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax_a.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=1.05, alpha=0.75)
    ax_a.text(-0.95 * lim, 0.89 * lim, "Pyramidal facet normal (±20.5°)", color="#4cc9f0", fontsize=8.3, fontweight="bold")
    ax_a.text(-0.95 * lim, -0.93 * lim, "White dotted circle: beamstop edge (r = 31 px)", color="#ffffff", fontsize=7.9)
    ax_a.set_xlim(-lim, lim); ax_a.set_ylim(-lim, lim)
    ax_a.set_xlabel("q_x (nm⁻¹)", fontsize=9.8); ax_a.set_ylabel("q_∥ along 5-fold axis (nm⁻¹)", fontsize=9.8)
    ax_a.set_title(
        f"A. New D_5h-UDPR 3D Diffraction — Meridional Slice\n({n}³, d_min = {d_min:.2f} nm: Sharp Layer Lines & Facet X-Arms)",
        fontsize=10.1,
        fontweight="bold",
    )
    fig.colorbar(im_a, ax=ax_a, shrink=0.84, pad=0.02, label="I_d5h(q)^0.18")

    # Panel B: New 3D Diffraction Intensity — Equatorial Slice (q_|| = 0) + Off-Equatorial Facet Cone Inset
    ax_b = fig.add_subplot(gs[0, 1])
    im_b = ax_b.imshow(np.clip(equat_0, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext_q)
    ax_b.plot(q_bstop * np.cos(th_ring), q_bstop * np.sin(th_ring), ":", color="#ffffff", lw=0.95, alpha=0.82)
    ax_b.set_xlim(-lim, lim); ax_b.set_ylim(-lim, lim)
    ax_b.set_xlabel("q_x (nm⁻¹)", fontsize=9.8); ax_b.set_ylabel("q_y (nm⁻¹)", fontsize=9.8)
    ax_b.set_title(
        f"B. New D_5h-UDPR 3D Diffraction — Equatorial Slice (q_∥ = 0)\nConcentric Rings + Subtle 10-Fold Facet Ripples Out to {d_min:.2f} nm",
        fontsize=10.1,
        fontweight="bold",
    )
    fig.colorbar(im_b, ax=ax_b, shrink=0.84, pad=0.02, label="I_d5h(q)^0.18")

    ins_off = ax_b.inset_axes([0.62, 0.61, 0.35, 0.35])
    ins_off.imshow(np.clip(off_equat, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext_q)
    ins_off.set_xlim(-0.22, 0.22); ins_off.set_ylim(-0.22, 0.22)
    ins_off.set_xticks([]); ins_off.set_yticks([])
    for sp in ins_off.spines.values():
        sp.set_edgecolor("#ffffff"); sp.set_linewidth(0.8)
    ins_off.set_title(f"q_∥ = +{q_off_val:.3f} nm⁻¹", color="white", fontsize=7.2, fontweight="bold", pad=2.5)

    # Panel C: Shell-Normalized Equatorial Diffraction Anisotropy I(qx, qy, 0) / <I(q_perp)>_phi
    ax_c = fig.add_subplot(gs[0, 2])
    im_c = ax_c.imshow(eq_aniso.T, origin="lower", cmap="RdBu_r", vmin=0.55, vmax=1.45, extent=ext_q)
    for k in range(10):
        ang = k * np.pi / 5.0
        ax_c.plot([0.075 * np.cos(ang), 0.25 * np.cos(ang)], [0.075 * np.sin(ang), 0.25 * np.sin(ang)], ":", color="#222222", lw=0.75, alpha=0.55)
    ax_c.set_xlim(-0.265, 0.265); ax_c.set_ylim(-0.265, 0.265)
    ax_c.set_xlabel("q_x (nm⁻¹)", fontsize=9.8); ax_c.set_ylabel("q_y (nm⁻¹)", fontsize=9.8)
    ax_c.set_title(
        "C. Shell-Normalized Equatorial Diffraction I(q_⊥, φ, 0) / ⟨I⟩_φ\n10-Fold Decagonal Facet Streaks From Pentagonal Real-Space Waist",
        fontsize=10.1,
        fontweight="bold",
    )
    fig.colorbar(im_c, ax=ax_c, shrink=0.84, pad=0.02, label="I(q_x, q_y, 0) / ⟨I(q_⊥)⟩_φ")

    # Panel D: Companion True-D5h Real-Space Object (Meridional Bipyramid + Pentagonal Equatorial Waist)
    sub_d = gs[1, 0].subgridspec(1, 2, width_ratios=[0.88, 1.12], wspace=0.22)
    ax_d1 = fig.add_subplot(sub_d[0, 0])
    hw_x_m = int(round(22.0 / dx_nm))
    hw_z_m = int(round(40.0 / dx_nm))
    ext_z = [-hw_x_m * dx_nm, hw_x_m * dx_nm, -hw_z_m * dx_nm, hw_z_m * dx_nm]
    rho_merid = rho_d5h_full[c - hw_x_m : c + hw_x_m + 1, c, c - hw_z_m : c + hw_z_m + 1].T / (stats_d5h["core_median_rho"] + 1e-12)
    ax_d1.imshow(rho_merid, origin="lower", cmap="magma", vmin=0.0, vmax=1.25, extent=ext_z)
    ax_d1.set_xlabel("x (nm)", fontsize=9.3); ax_d1.set_ylabel("z along 5-fold axis (nm)", fontsize=9.3)
    cv_pct = 100.0 * stats_d5h["cv_interior_core"]
    ax_d1.set_title(f"D1. Meridional ρ(x,0,z)\nCV_core = {cv_pct:.2f}%", fontsize=9.3, fontweight="bold")

    ax_d2 = fig.add_subplot(sub_d[0, 1])
    hw_xy = int(round(18.5 / dx_nm))
    ext_xy = [-hw_xy * dx_nm, hw_xy * dx_nm, -hw_xy * dx_nm, hw_xy * dx_nm]
    eq_crop = eq_norm[c - hw_xy : c + hw_xy + 1, c - hw_xy : c + hw_xy + 1].T
    im_d2 = ax_d2.imshow(eq_crop, origin="lower", cmap="magma", vmin=0.0, vmax=1.25, extent=ext_xy)
    th_p = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    ax_d2.plot(rc_pent * np.cos(th_p), rc_pent * np.sin(th_p), "-", color="#4cc9f0", lw=2.1)
    m5_pct = pent_info["pentagon_m5_modulation_pct"]
    ax_d2.set_xlabel("x (nm)", fontsize=9.3); ax_d2.set_ylabel("y (nm)", fontsize=9.3)
    ax_d2.set_title(f"D2. Equatorial ρ(x,y,0)\nPentagon (m=5: {m5_pct:.1f}%)", fontsize=9.3, fontweight="bold")
    fig.colorbar(im_d2, ax=ax_d2, orientation="horizontal", shrink=0.86, pad=0.14, label="ρ / ρ_bulk")

    # Panel E: 1D Equatorial & Longitudinal Diffraction Profiles (Comparing Previous D_5d vs New True-D_5h UD-PR-ID5)
    ax_e = fig.add_subplot(gs[1, 1])
    r_all = np.arange(0, c - 3)
    q_all = q_axis[c + r_all]
    rp_int = np.rint(np.hypot(ax_f[:, None], ax_f[None, :])).astype(np.int32)
    eq_s_new = vol_d5h_clean[:, :, c - 1 : c + 2].mean(axis=2)
    eq_s_old = vol_prev_ud_clean[:, :, c - 1 : c + 2].mean(axis=2)
    eq_new_1d = np.array([float(eq_s_new[rp_int == r0].mean()) if np.any(rp_int == r0) else float(eq_s_new[c, c]) for r0 in r_all])
    eq_old_1d = np.array([float(eq_s_old[rp_int == r0].mean()) if np.any(rp_int == r0) else float(eq_s_old[c, c]) for r0 in r_all])
    par_mask = rp_int <= 2
    par_new_1d = np.array([0.5 * float(vol_d5h_clean[par_mask, c + r0].mean() + vol_d5h_clean[par_mask, c - r0].mean()) for r0 in r_all])

    ax_e.axvspan(0.0, q_bstop, color="#4cc9f0", alpha=0.14, label="Self-consistent inpainted beamstop (r < 31 px)")
    ax_e.semilogy(q_all, np.maximum(eq_old_1d, 2e-6), "--", lw=1.7, color="#888888", label="Previous D_5d (round waist) Equatorial I(q_⊥, 0)")
    ax_e.semilogy(q_all, np.maximum(eq_new_1d, 2e-6), "-", lw=2.3, color="#d95f02", label="New True-D_5h (pentagon) Equatorial I(q_⊥, 0)")
    ax_e.semilogy(q_all, np.maximum(par_new_1d, 2e-6), "-", lw=2.0, color="#1b9e77", label="New True-D_5h Longitudinal I(0, q_∥)")
    ax_e.set_xlim(0.0, q_max)
    ax_e.set_ylim(2e-5, max(5e2, float(eq_new_1d[0] * 1.6)))
    ax_e.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=9.8)
    ax_e.set_ylabel("Coherent 3D Diffraction Intensity (photon units)", fontsize=9.8)
    ax_e.set_title(
        "E. Complete q = 0 → 0.273 nm⁻¹ 1D Diffraction Profiles\nPreserved Radial Power + Clean Subsidiary Bessel Oscillations",
        fontsize=10.1,
        fontweight="bold",
    )
    ax_e.legend(fontsize=7.6, loc="upper right", frameon=True)
    ax_e.grid(alpha=0.25, which="both")

    # Panel F: Gold-Standard Split-Half Validation (Unassisted vs Positivity PR vs Previous D_5d UDPR vs New True-D_5h UDPR)
    ax_f_plt = fig.add_subplot(gs[1, 2])
    q_v = comp_tbl["q_nm_inv"].to_numpy()
    ax_f_plt.plot(q_v, comp_tbl["unassisted_voxel_cc_star"].to_numpy(), "s:", ms=3.2, lw=1.5, color="#7570b3",
                  label=f"Unassisted ID5 Voxel CC* (0.50 @ {res_crossings['vox_nopr_d_ccstar50']:.2f} nm)")
    ax_f_plt.plot(q_v, comp_tbl["positivity_pr_voxel_cc_star"].to_numpy(), "^--", ms=3.4, lw=1.6, color="#888888",
                  label=f"Positivity PR Voxel CC* (0.50 @ {res_crossings['vox_old_pr_d_ccstar50']:.2f} nm)")
    ax_f_plt.plot(q_v, comp_tbl["prev_d5d_udpr_voxel_cc_star"].to_numpy(), "--", lw=1.9, color="#d95f02",
                  label=f"Previous D_5d UDPR Voxel CC* (0.50 @ {res_crossings['vox_prev_ud_d_ccstar50']:.2f} nm)")
    ax_f_plt.plot(q_v, comp_tbl["d5h_pentagon_voxel_cc_star"].to_numpy(), "o-", ms=4.0, lw=2.4, color="#1b9e77",
                  label=f"New True-D_5h Pentagon Voxel CC* (0.50 @ {res_crossings['vox_d5h_d_ccstar50']:.2f} nm!)")
    ax_f_plt.plot(q_v, comp_tbl["d5h_pentagon_merid_cc_star"].to_numpy(), "-.", lw=1.9, color="#e7298a",
                  label=f"New True-D_5h Meridional CC* ({res_crossings['merid_d5h_outer_ccstar']:.3f} @ 3.75 nm!)")
    ax_f_plt.axhline(0.50, color="#1b9e77", ls=":", lw=1.0)
    ax_f_plt.axhline(0.143, color="#2b8cbe", ls=":", lw=1.0)
    ax_f_plt.set_xlim(0.015, float(q_v.max()) * 1.03); ax_f_plt.set_ylim(-0.04, 1.05)
    ax_f_plt.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=9.8)
    ax_f_plt.set_ylabel("Gold-Standard Split-Half Correlation", fontsize=9.8)
    ax_f_plt.set_title(
        "F. Independent Split-Half 3D Reproducibility (N=1,581 vs 1,577)\nSub-4 nm 3D Voxel & Meridional Fidelity Maintained With True D_5h",
        fontsize=10.0,
        fontweight="bold",
    )
    ax_f_plt.legend(fontsize=7.2, loc="lower left", frameon=True)
    ax_f_plt.grid(alpha=0.25)

    fig.suptitle(
        f"New 3D Diffraction Intensity Reconstruction Coupled With True-D_5h Uniform Pentagonal Bipyramid Object (N=3,158, {n}³, d_min = {d_min:.2f} nm)",
        fontsize=12.6,
        fontweight="bold",
    )
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def update_share_h5_and_slices_only(
    src_d5h_h5: Path,
    vol_raw_z: np.ndarray,
    vol_d5h_clean: np.ndarray,
    rho_d5h: np.ndarray,
    weight_z: np.ndarray,
    coord_scale: float,
    dx_nm: float,
    vox_cc_d5h: pl.DataFrame,
    rz_cc_d5h: pl.DataFrame,
    stats_d5h: dict,
    pent_info: dict,
    eq_norm: np.ndarray,
    rc_pent: np.ndarray,
    res_crossings: dict,
    share_dir: Path,
) -> Path:
    """Update HDF5 and 2D slice images in share_dir while keeping EMAIL_TO_COLLEAGUE.md untouched."""
    n = vol_d5h_clean.shape[0]
    c = n // 2
    vox_idx = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    q_1_over_d = ((vox_idx / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)).astype(np.float32)
    q_2pi_over_d = (2.0 * np.pi * q_1_over_d).astype(np.float32)
    x_real_nm = (vox_idx * dx_nm).astype(np.float32)
    q_max_grid = float(q_1_over_d[-1])
    d_min_grid = 1.0 / q_max_grid

    dst_h5 = share_dir / "bipyramid_id5_3d_recon_N3158.h5"
    with h5py.File(dst_h5, "r") as old_fh:
        vol_nopr_clean = old_fh["intensity_unassisted_id5"][:]

    with h5py.File(src_d5h_h5, "r") as src:
        frame_ids = src["frame_id"][:]
        fl_init = src["fluence_initial"][:]
        fl_final = src["fluence_final"][:]
        src_attrs = dict(src.attrs.items())

    rmin_px = float(src_attrs.get("minimum_detector_radius", 31.0))
    r_min_vox = rmin_px * coord_scale
    ax_f = np.arange(n, dtype=np.float32) - np.float32(0.5 * (n - 1.0))
    rr_3d = np.sqrt(ax_f[:, None, None] ** 2 + ax_f[None, :, None] ** 2 + ax_f[None, None, :] ** 2)
    vol_pr_measured_only = np.where(rr_3d >= r_min_vox, vol_d5h_clean, 0.0).astype(np.float32)
    supp_u8 = (rho_d5h > (0.015 * max(float(rho_d5h.max()), 1e-12))).astype(np.uint8)

    tmp_h5 = share_dir / ".tmp_bipyramid_id5_3d_recon_N3158.h5"
    with h5py.File(tmp_h5, "w") as fh:
        ds_pr = fh.create_dataset("intensity_pr_clean", data=vol_d5h_clean.astype("f4"), shuffle=True, compression="gzip", compression_opts=3)
        ds_pr.attrs["description"] = "Primary recommended 3D diffraction intensity: True-D5h Uniform-Density Phase-Retrieval-Assisted ID5 coherent volume including self-consistent inpainted beamstop peak"
        ds_m = fh.create_dataset("intensity_bg_subtracted", data=vol_pr_measured_only, shuffle=True, compression="gzip", compression_opts=3)
        ds_m.attrs["description"] = "Same True-D5h UD-PR-assisted coherent 3D intensity with central beamstop sphere (r < 31 px) masked to 0"
        ds_nopr = fh.create_dataset("intensity_unassisted_id5", data=vol_nopr_clean.astype("f4"), shuffle=True, compression="gzip", compression_opts=3)
        ds_nopr.attrs["description"] = "Gas-subtracted Unassisted ID5 coherent 3D intensity baseline on the same N=3,158 dataset"
        ds_i = fh.create_dataset("intensity", data=vol_raw_z.astype("f4"), shuffle=True, compression="gzip", compression_opts=3)
        ds_i.attrs["description"] = "Raw NeoEMC E+M volume (including smooth Poisson carrier-gas floor)"
        ds_r = fh.create_dataset("real_space_density", data=rho_d5h.astype("f4"), shuffle=True, compression="gzip", compression_opts=3)
        ds_r.attrs["description"] = f"True-D5h quasi-uniform 3D pentagonal bipyramid electron density rho(x,y,z) ({dx_nm:.4f} nm/voxel, interior CV_core={100*stats_d5h['cv_interior_core']:.2f}%, m=5 pentagon modulation={pent_info['pentagon_m5_modulation_pct']:.2f}%)"
        ds_s = fh.create_dataset("real_space_support", data=supp_u8, shuffle=True, compression="gzip", compression_opts=3)
        ds_s.attrs["description"] = "Binary 3D nanoparticle support mask S(x,y,z) (uint8)"
        fh.create_dataset("weight", data=weight_z.astype("f4"), shuffle=True, compression="gzip", compression_opts=3)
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
        fh.attrs["real_space_point_group"] = "D5h (pentagonal bipyramid: D5 + horizontal mirror z -> -z, without 3D inversion)"
        fh.attrs["real_space_interior_cv"] = float(stats_d5h["cv_interior_core"])
        fh.attrs["real_space_pentagon_m5_pct"] = float(pent_info["pentagon_m5_modulation_pct"])
        fh.attrs["real_space_split_half_cc"] = float(stats_d5h["split_half_real_space_cc"])
        fh.attrs["axis_convention"] = (
            f"All 3D volumes have shape ({n}, {n}, {n}) corresponding to (x/qx, y/qy, z/q_parallel). "
            f"Array axis 2 is the 5-fold bipyramid long axis; axes 0 and 1 span the equatorial plane; center index is {c}."
        )
    tmp_h5.replace(dst_h5)

    joined_val = vox_cc_d5h.join(
        rz_cc_d5h.select("r_vox", pl.col("id5_cc_half").alias("meridional_cc_half"), pl.col("id5_cc_star").alias("meridional_cc_star")),
        on="r_vox",
        how="left",
    )
    joined_val.write_csv(share_dir / "split_half_fsc_validation.csv")

    c_vec = np.full(3, 0.5 * (n - 1.0))
    rm18 = Rotation.from_euler("z", 18.0, degrees=True).as_matrix()
    vol_rot18 = affine_transform(vol_d5h_clean, rm18, offset=c_vec - rm18 @ c_vec, order=1, mode="constant", cval=0.0)
    merid_0 = vol_d5h_clean[:, c, :].T
    merid_18 = vol_rot18[:, c, :].T
    equat_0 = vol_d5h_clean[:, :, c].T
    dz_vox = int(round(0.022 / float(q_1_over_d[1] - q_1_over_d[0])))
    q_off_val = float(q_1_over_d[c + dz_vox])
    off_equat = vol_d5h_clean[:, :, c + dz_vox].T

    slices_dir = share_dir / "slices_2d"
    np.savez_compressed(
        slices_dir / "slices_2d_float32.npz",
        q_1_over_d_nm_inv=q_1_over_d,
        x_real_space_nm=x_real_nm,
        meridional_phi00deg_pr_clean=merid_0.astype(np.float32),
        meridional_phi18deg_pr_clean=merid_18.astype(np.float32),
        equatorial_qpar0_pr_clean=equat_0.astype(np.float32),
        off_equatorial_qpar0p022_pr_clean=off_equat.astype(np.float32),
        real_space_meridional=rho_d5h[:, c, :].T.astype(np.float32),
        real_space_equatorial=rho_d5h[:, :, c].T.astype(np.float32),
    )

    meas_pos = vol_pr_measured_only[vol_pr_measured_only > 1e-5] ** 0.18
    vmax = float(np.percentile(meas_pos, 99.88))
    vmin = float(np.percentile(meas_pos, 2.0))
    ext = [float(q_1_over_d[0]), float(q_1_over_d[-1]), float(q_1_over_d[0]), float(q_1_over_d[-1])]
    lim = round(q_max_grid * 0.996, 4)
    alpha_rad = np.arctan(29.57 / 79.34)
    qq = np.linspace(0.022, lim * 0.92, 90)
    th_ring = np.linspace(0.0, 2.0 * np.pi, 240)
    q_bstop = float((r_min_vox / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM))

    fig = plt.figure(figsize=(14.8, 12.4), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig)
    for sub, sl, ttl, xl, yl, show_cone in [
        (gs[0, 0], merid_0, f"A. True-D5h UDPR Meridional Slice (φ = 0°, d_min = {d_min_grid:.2f} nm)\nInpainted Beamstop Core, Layer Lines & ±20.5° Facet X-Arms", "q_x (nm⁻¹)", "q_∥ along 5-fold axis (nm⁻¹)", True),
        (gs[0, 1], equat_0, f"B. True-D5h UDPR Equatorial Slice (q_∥ = 0, d_min = {d_min_grid:.2f} nm)\nSmooth Concentric Rings + 10-Fold Facet Modulation Out to {q_max_grid:.3f} nm⁻¹", "q_x (nm⁻¹)", "q_y (nm⁻¹)", False),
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
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_xlabel(xl, fontsize=10); ax.set_ylabel(yl, fontsize=10)
        ax.set_title(ttl, fontsize=10.3, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.84, pad=0.02, label="I_d5h(q)^0.18")

    sub_c = gs[1, 0].subgridspec(1, 2, width_ratios=[0.88, 1.12], wspace=0.22)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    hw_xm = int(round(22.0 / dx_nm)); hw_zm = int(round(40.0 / dx_nm))
    ext_r = [-hw_xm * dx_nm, hw_xm * dx_nm, -hw_zm * dx_nm, hw_zm * dx_nm]
    rho_merid = rho_d5h[c - hw_xm : c + hw_xm + 1, c, c - hw_zm : c + hw_zm + 1].T / (stats_d5h["core_median_rho"] + 1e-12)
    ax_c1.imshow(rho_merid, origin="lower", cmap="magma", vmin=0.0, vmax=1.25, extent=ext_r)
    ax_c1.set_xlabel("x (nm)", fontsize=9.5); ax_c1.set_ylabel("z along 5-fold axis (nm)", fontsize=9.5)
    cv_pct = 100.0 * stats_d5h["cv_interior_core"]
    ax_c1.set_title(f"C1. Uniform ρ(x, 0, z)\nCV_core = {cv_pct:.2f}%", fontsize=9.2, fontweight="bold")

    ax_c2 = fig.add_subplot(sub_c[0, 1])
    hw_xy = int(round(18.5 / dx_nm)); ext_xy = [-hw_xy * dx_nm, hw_xy * dx_nm, -hw_xy * dx_nm, hw_xy * dx_nm]
    im_c2 = ax_c2.imshow(eq_norm[c - hw_xy : c + hw_xy + 1, c - hw_xy : c + hw_xy + 1].T, origin="lower", cmap="magma", vmin=0.0, vmax=1.25, extent=ext_xy)
    th_p = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    ax_c2.plot(rc_pent * np.cos(th_p), rc_pent * np.sin(th_p), "-", color="#4cc9f0", lw=2.0)
    m5_pct = pent_info["pentagon_m5_modulation_pct"]
    ax_c2.set_xlabel("x (nm)", fontsize=9.5); ax_c2.set_ylabel("y (nm)", fontsize=9.5)
    ax_c2.set_title(f"C2. Equatorial ρ(x, y, 0)\nPentagon (m=5: {m5_pct:.1f}%)", fontsize=9.2, fontweight="bold")
    fig.colorbar(im_c2, ax=ax_c2, orientation="horizontal", shrink=0.86, pad=0.14, label="ρ / ρ_bulk")

    ax_d = fig.add_subplot(gs[1, 1])
    r_all = np.arange(0, c - 3); q_all = q_1_over_d[c + r_all]
    rp_int = np.rint(np.hypot(ax_f[:, None], ax_f[None, :])).astype(np.int32)
    eq_slab = vol_d5h_clean[:, :, c - 1 : c + 2].mean(axis=2)
    eq_1d = np.array([float(eq_slab[rp_int == r0].mean()) if np.any(rp_int == r0) else float(eq_slab[c, c]) for r0 in r_all])
    par_mask = rp_int <= 2
    par_1d = np.array([0.5 * float(vol_d5h_clean[par_mask, c + r0].mean() + vol_d5h_clean[par_mask, c - r0].mean()) for r0 in r_all])
    ax_d.axvspan(0.0, q_bstop, color="#4cc9f0", alpha=0.14, label="Inpainted beamstop (r < 31 px)")
    ax_d.semilogy(q_all, np.maximum(eq_1d, 2e-6), "-", lw=2.3, color="#d95f02", label="Equatorial I_d5h(q_⊥, q_∥=0)")
    ax_d.semilogy(q_all, np.maximum(par_1d, 2e-6), "-", lw=2.0, color="#1b9e77", label="Longitudinal I_d5h(q_⊥=0, q_∥)")
    ax_d.set_xlim(0.0, q_max_grid); ax_d.set_ylim(2e-5, max(5e2, float(eq_1d[0] * 1.6)))
    ax_d.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=10); ax_d.set_ylabel("Coherent Intensity (photon units, log scale)", fontsize=10)
    ax_d.grid(alpha=0.25, which="both")
    ax_d2 = ax_d.twinx()
    d50_vox = res_crossings["vox_d5h_d_ccstar50"]
    ax_d2.plot(vox_cc_d5h["q_nm_inv"].to_numpy(), vox_cc_d5h["voxel_cc_half"].to_numpy(), "o--", ms=3.3, lw=1.7, color="#377eb8", label="3D Voxel Split-Half CC_1/2 (N=1581 vs 1577)")
    ax_d2.plot(vox_cc_d5h["q_nm_inv"].to_numpy(), vox_cc_d5h["voxel_cc_star"].to_numpy(), "-", lw=2.1, color="#7570b3", label=f"3D Voxel Full-Dataset CC* (0.50 @ {d50_vox:.2f} nm!)")
    ax_d2.axhline(0.50, color="#7570b3", ls=":", lw=1.1); ax_d2.axhline(0.143, color="#377eb8", ls=":", lw=1.0)
    ax_d2.set_ylim(-0.04, 1.05); ax_d2.set_ylabel("3D Voxel Split-Half Reproducibility (CC)", fontsize=10, color="#377eb8")
    ax_d2.tick_params(axis="y", labelcolor="#377eb8")
    h1, l1 = ax_d.get_legend_handles_labels(); h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="lower left", frameon=True)
    ax_d.set_title("D. Extended Wide-q 1D Profiles & 3D Voxel Split-Half Validation", fontsize=10.4, fontweight="bold")
    fig.suptitle(f"True-D5h Uniform-Density Phase-Retrieval-Assisted 3D Reconstruction (N=3,158, {n}³, d_min = {d_min_grid:.2f} nm)", fontsize=12.3, fontweight="bold")
    overview_path = share_dir / "2d_slices_overview.png"
    fig.savefig(overview_path, dpi=180)
    plt.close(fig)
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

    # Load precomputed Unassisted, Positivity-PR, and Previous D5d-UDPR curves from outputs/
    prev_tbl = pl.read_csv(outputs_dir / "fsc_uniform_density_comparison.csv")
    prev_summ = json.loads((outputs_dir / "uniform_density_pr_summary.json").read_text(encoding="utf-8"))
    _, vol_prev_ud_clean, _, _, _ = load_pr_recon(neo_root / "sz16_highres_full_udpr_wideq480_ia_to_id5/reconstruction.h5")

    # Load New Coupled True-D5h Pentagon UD-PR-ID5 (Full + Half-1 + Half-2)
    src_d5h_h5 = neo_root / "sz16_highres_full_d5h_udpr_wideq480_ia_to_id5/reconstruction.h5"
    v_d5h_raw, v_d5h_clean, rho_d5h_full, w_d5h, attrs_d5h = load_pr_recon(src_d5h_h5)
    _, vh1_d5h_clean, rho_d5h_h1, wh1_d5h, _ = load_pr_recon(neo_root / "sz16_highres_half1_d5h_udpr_wideq480_ia_to_id5/reconstruction.h5")
    _, vh2_d5h_clean, rho_d5h_h2, wh2_d5h, _ = load_pr_recon(neo_root / "sz16_highres_half2_d5h_udpr_wideq480_ia_to_id5/reconstruction.h5")

    cs_new = float(attrs_d5h["coordinate_scale"])
    n_new = v_d5h_clean.shape[0]
    c_new_vec = np.full(3, 0.5 * (n_new - 1.0))

    vh2_d5h_al, align_cc_d5h, deg_d5h = align_id5_fast(vh1_d5h_clean, vh2_d5h_clean)
    rm_d5h = Rotation.from_euler("z", deg_d5h, degrees=True).as_matrix()
    wh2_d5h_al = affine_transform(wh2_d5h, rm_d5h, offset=c_new_vec - rm_d5h @ c_new_vec, order=1, mode="constant", cval=0.0) if abs(deg_d5h) > 1e-6 else wh2_d5h

    rz_d5h = compute_coherent_meridional_correlations(vh1_d5h_clean, wh1_d5h, vh2_d5h_al, wh2_d5h_al, cs_new, step_vox=6.0)
    vox_d5h = compute_3d_voxel_split_half_cc(vh1_d5h_clean, wh1_d5h, vh2_d5h_al, wh2_d5h_al, cs_new, step_vox=6.0)

    dq_new = 1.0 / (cs_new * EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
    dx_nm = 1.0 / (n_new * dq_new)
    stats_d5h = compute_real_space_uniformity_stats(rho_d5h_full, rho_d5h_h1, rho_d5h_h2, dx_nm)
    eq_norm, rc_pent, pent_info = measure_equatorial_pentagon_contour(rho_d5h_full, dx_nm)
    _, _, pent_h1 = measure_equatorial_pentagon_contour(rho_d5h_h1, dx_nm)
    _, _, pent_h2 = measure_equatorial_pentagon_contour(rho_d5h_h2, dx_nm)

    # Direct full-volume correlation between previous D5d diffraction volume and new True-D5h diffraction volume
    v_prev_al, cc_prev_vs_new, _ = align_id5_fast(v_d5h_clean, vol_prev_ud_clean)
    full_3d_corr = float(
        np.dot(v_d5h_clean.ravel().astype(np.float64), v_prev_al.ravel().astype(np.float64))
        / ((np.linalg.norm(v_d5h_clean) + 1e-12) * (np.linalg.norm(v_prev_al) + 1e-12))
    )

    _, vox_d5h_d50 = find_threshold_crossing(vox_d5h["q_nm_inv"].to_numpy(), vox_d5h["voxel_cc_star"].to_numpy(), 0.50)
    _, vox_d5h_d143 = find_threshold_crossing(vox_d5h["q_nm_inv"].to_numpy(), vox_d5h["voxel_cc_half"].to_numpy(), 0.143)
    _, merid_d5h_d50 = find_threshold_crossing(rz_d5h["q_nm_inv"].to_numpy(), rz_d5h["id5_cc_star"].to_numpy(), 0.50)

    res_crossings = {
        "vox_nopr_d_ccstar50": prev_summ["resolutions"]["vox_nopr_d_ccstar50"],
        "vox_old_pr_d_ccstar50": prev_summ["resolutions"]["vox_old_pr_d_ccstar50"],
        "vox_prev_ud_d_ccstar50": prev_summ["resolutions"]["vox_ud_pr_d_ccstar50"],
        "vox_d5h_d_ccstar50": round(vox_d5h_d50, 2),
        "vox_d5h_d_cc143": round(vox_d5h_d143, 2),
        "merid_d5h_d_ccstar50": round(merid_d5h_d50, 2),
        "vox_d5h_outer_ccstar": round(float(vox_d5h["voxel_cc_star"][-1]), 4),
        "vox_d5h_outer_cchalf": round(float(vox_d5h["voxel_cc_half"][-1]), 4),
        "merid_d5h_outer_ccstar": round(float(rz_d5h["id5_cc_star"][-1]), 4),
        "merid_d5h_outer_cchalf": round(float(rz_d5h["id5_cc_half"][-1]), 4),
    }

    comp_tbl = prev_tbl.select(
        "r_vox",
        "q_nm_inv",
        "d_full_period_nm",
        "d_half_period_nm",
        "unassisted_voxel_cc_star",
        "positivity_pr_voxel_cc_star",
        pl.col("uniform_pr_voxel_cc_star").alias("prev_d5d_udpr_voxel_cc_star"),
        pl.col("uniform_pr_merid_cc_star").alias("prev_d5d_udpr_merid_cc_star"),
    ).join(
        vox_d5h.select(
            "r_vox",
            pl.col("voxel_cc_half").alias("d5h_pentagon_voxel_cc_half"),
            pl.col("voxel_cc_star").alias("d5h_pentagon_voxel_cc_star"),
        ),
        on="r_vox",
        how="inner",
    ).join(
        rz_d5h.select(
            "r_vox",
            pl.col("id5_cc_half").alias("d5h_pentagon_merid_cc_half"),
            pl.col("id5_cc_star").alias("d5h_pentagon_merid_cc_star"),
        ),
        on="r_vox",
        how="left",
    )
    comp_tbl.write_csv(outputs_dir / "fsc_d5h_pentagon_comparison.csv")
    with pl.Config(tbl_rows=45, tbl_cols=14, tbl_width_chars=180):
        print("\n=== TRUE-D5h PENTAGON UD-PR-ID5 SPLIT-HALF VALIDATION (N=3,158, 483^3) ===")
        print(comp_tbl)

    fig13 = make_fig13_d5h_diffraction_and_object(
        v_d5h_clean,
        vol_prev_ud_clean,
        rho_d5h_full,
        stats_d5h,
        pent_info,
        eq_norm,
        rc_pent,
        comp_tbl,
        res_crossings,
        cs_new,
        dx_nm,
        outputs_dir / "fig13_d5h_pentagon_3d_diffraction_and_object.png",
    )
    print(f"Wrote {fig13}", flush=True)

    overview_png = update_share_h5_and_slices_only(
        src_d5h_h5,
        v_d5h_raw,
        v_d5h_clean,
        rho_d5h_full,
        w_d5h,
        cs_new,
        dx_nm,
        vox_d5h,
        rz_d5h,
        stats_d5h,
        pent_info,
        eq_norm,
        rc_pent,
        res_crossings,
        share_dir,
    )
    print(f"Updated share folder HDF5 & overview (EMAIL_TO_COLLEAGUE.md untouched): {overview_png}", flush=True)

    summary = {
        "n_frames_selected": 3158,
        "grid_shape": [n_new, n_new, n_new],
        "q_max_nm_inv": round(float(((0.5 * (n_new - 1.0)) / cs_new) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)), 4),
        "d_min_full_period_nm": round(float(1.0 / (((0.5 * (n_new - 1.0)) / cs_new) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM))), 2),
        "d5h_inpainted_central_peak_I0": round(float(v_d5h_clean[n_new // 2, n_new // 2, n_new // 2]), 2),
        "split_half_inner_align_cc": round(align_cc_d5h, 4),
        "corr_3d_intensity_vs_prev_d5d_udpr": round(full_3d_corr, 6),
        "inner_cc_vs_prev_d5d_udpr": round(cc_prev_vs_new, 6),
        "resolutions": res_crossings,
        "real_space_d5h_stats": {
            **stats_d5h,
            **pent_info,
            "half1_pentagon_m5_pct": pent_h1["pentagon_m5_modulation_pct"],
            "half2_pentagon_m5_pct": pent_h2["pentagon_m5_modulation_pct"],
        },
    }
    (outputs_dir / "d5h_pentagon_recon_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("True-D5h Pentagon Recon Summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
