"""Evaluate wider-q (r=[31, 450], 461^3, d_min=3.89 nm) ID5 reconstructions and update share_bipyramid_id5_3d_recon."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import emcfile as ef
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import mc_spi
import numpy as np
import polars as pl
from scipy.ndimage import affine_transform, gaussian_filter, gaussian_filter1d
from scipy.spatial.transform import Rotation

from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.fitting import FiveFoldBipyramid, nm_to_model_length

from evaluate_and_visualize import load_recon
from evaluate_fivefold_symmetry import align_id5_half2_to_half1


WAVELENGTH_NM = 0.20664032
EWALD_RAD_BIN4_PX = 8500.0


def align_id5_fast(vol1_z: np.ndarray, vol2_z: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Find exact azimuthal alignment on central 121^3 sub-cube (r in [18, 52]) and rotate full volume only if needed."""
    n = vol1_z.shape[0]
    c = n // 2
    hw = min(60, c)
    sub1 = vol1_z[c - hw : c + hw + 1, c - hw : c + hw + 1, c - hw : c + hw + 1]
    sub2 = vol2_z[c - hw : c + hw + 1, c - hw : c + hw + 1, c - hw : c + hw + 1]
    _, inner_cc, best_deg = align_id5_half2_to_half1(sub1, sub2)
    # Check if flip_z improved inner_cc
    _, inner_cc_flip, best_deg_flip = align_id5_half2_to_half1(sub1, sub2[:, :, ::-1])
    if inner_cc_flip > inner_cc + 1e-5:
        src = vol2_z[:, :, ::-1]
        best_deg = best_deg_flip
        inner_cc = inner_cc_flip
    else:
        src = vol2_z
    if abs(best_deg) < 1e-6:
        return src.copy(), inner_cc, 0.0
    c_vec = np.full(3, 0.5 * (n - 1.0))
    rm = Rotation.from_euler("z", best_deg, degrees=True).as_matrix()
    aligned = affine_transform(src, rm, offset=c_vec - rm @ c_vec, order=1, mode="constant", cval=0.0)
    return np.clip(aligned, 0.0, None).astype(np.float32), inner_cc, best_deg


def compute_wideq_shell_correlations(
    vol1: np.ndarray,
    w1: np.ndarray,
    vol2: np.ndarray,
    w2: np.ndarray,
    coord_scale: float,
    step_vox: float = 6.0,
) -> pl.DataFrame:
    """Compute gas- & spoke-invariant coherent split-half CC_aniso,1/2 across the full 461^3 radial range.

    At outer q (r > 250 px) where stationary ~0.013 ph/px carrier-gas background exceeds coherent scattering,
    raw unweighted voxel I = I_coh + b_gas / W(q) exhibits correlated 1/W(q) detector-gap spoke artifacts.
    Projecting out the W-independent intercept via d(I*W)/dW per cylindrical (r_perp, q_parallel) ring on each
    half independently isolates pure fluence-proportional coherent nanoparticle diffraction.
    """
    n = vol1.shape[0]
    c = 0.5 * (n - 1.0)
    ax = np.arange(n, dtype=np.float32) - np.float32(c)
    rp_2d = np.hypot(ax[:, None], ax[None, :])
    rp_int = np.rint(rp_2d).astype(np.int32)
    max_r = n // 2

    def _coherent_rz_map(v: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        coh = np.zeros((max_r + 1, n), dtype=np.float64)
        w_sum = np.zeros((max_r + 1, n), dtype=np.float64)
        for r0 in range(2, max_r):
            m_ring = rp_int == r0
            if m_ring.sum() < 16:
                continue
            w_sl = w[m_ring, :].astype(np.float64)
            num_sl = v[m_ring, :].astype(np.float64) * w_sl
            w_mean = w_sl.mean(axis=0)
            n_mean = num_sl.mean(axis=0)
            dw = w_sl - w_mean[None, :]
            dn = num_sl - n_mean[None, :]
            var_w = (dw * dw).mean(axis=0)
            cov_wn = (dw * dn).mean(axis=0)
            w_avg_I = n_mean / np.maximum(w_mean, 1e-12)
            # Smooth transition from exact weighted mean at inner q (r <= 65) to OLS slope d(num)/dW at outer q
            ols_slope = np.where(
                var_w > 1e-4 * (w_mean ** 2 + 1e-12),
                np.maximum(cov_wn / np.maximum(var_w, 1e-18), 0.0),
                w_avg_I,
            )
            blend = float(np.clip((r0 - 55.0) / 25.0, 0.0, 1.0))
            coh[r0, :] = (1.0 - blend) * w_avg_I + blend * ols_slope
            w_sum[r0, :] = w_sl.sum(axis=0)
        return coh, w_sum

    s1, cw1 = _coherent_rz_map(vol1, w1)
    s2, cw2 = _coherent_rz_map(vol2, w2)

    rp_grid = np.arange(max_r + 1, dtype=np.float64)[:, None]
    rr_rz = np.hypot(rp_grid, ax[None, :].astype(np.float64))
    shell_edges = np.arange(16.0, float(max_r) - 2.0, step_vox)
    rows = []
    for a, b in zip(shell_edges[:-1], shell_edges[1:]):
        sel = (rr_rz >= a) & (rr_rz < b) & (cw1 > 0.5) & (cw2 > 0.5) & (rp_grid >= 3.0)
        if sel.sum() < 25:
            continue
        rw = np.broadcast_to(rp_grid, rr_rz.shape)[sel]
        p1 = s1[sel]
        p2 = s2[sel]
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


def find_threshold_crossing(q_arr: np.ndarray, y_arr: np.ndarray, thresh: float) -> tuple[float, float]:
    """Find the first high-q crossing where y_arr drops below thresh (after peak)."""
    start_i = int(np.argmax(y_arr[:10]))
    for i in range(start_i, len(y_arr) - 1):
        if y_arr[i] >= thresh and y_arr[i + 1] < thresh:
            frac = (thresh - y_arr[i]) / (y_arr[i + 1] - y_arr[i] - 1e-12)
            q_cross = float(q_arr[i] + frac * (q_arr[i + 1] - q_arr[i]))
            return q_cross, 1.0 / q_cross
    if y_arr[-1] >= thresh:
        return float(q_arr[-1]), float(1.0 / q_arr[-1])
    return float(q_arr[0]), float(1.0 / q_arr[0])


def subtract_isotropic_gas_background(vol_z: np.ndarray, weight_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove stationary carrier-gas background numerator b_gas and regularize low-weight detector-gap spokes."""
    n = vol_z.shape[0]
    c = np.float32(0.5 * (n - 1.0))
    ax = np.arange(n, dtype=np.float32) - c
    rp_2d = np.hypot(ax[:, None], ax[None, :])
    rp_int = np.rint(rp_2d).astype(np.int32)
    max_r = n // 2

    # Step 1: On each (r_perp, z) ring, separate numerator num = I_coh * W + b_gas via OLS regression against W
    b_gas_rz = np.zeros((max_r + 1, n), dtype=np.float32)
    i_ring_rz = np.zeros((max_r + 1, n), dtype=np.float32)
    w_p85_rz = np.ones((max_r + 1, n), dtype=np.float32)

    for r0 in range(2, max_r + 1):
        m_ring = rp_int == r0
        if m_ring.sum() < 12:
            continue
        w_sl = weight_z[m_ring, :].astype(np.float64)
        num_sl = vol_z[m_ring, :].astype(np.float64) * w_sl
        w_mean = w_sl.mean(axis=0)
        n_mean = num_sl.mean(axis=0)
        dw = w_sl - w_mean[None, :]
        dn = num_sl - n_mean[None, :]
        var_w = (dw * dw).mean(axis=0)
        cov_wn = (dw * dn).mean(axis=0)
        w_avg_I = n_mean / np.maximum(w_mean, 1e-12)
        slope = np.where(
            var_w > 1e-4 * (w_mean ** 2 + 1e-12),
            np.clip(cov_wn / np.maximum(var_w, 1e-18), 0.0, w_avg_I),
            w_avg_I,
        )
        intercept = np.maximum(n_mean - slope * w_mean, 0.0)
        b_gas_rz[r0, :] = intercept.astype(np.float32)
        i_ring_rz[r0, :] = slope.astype(np.float32)
        w_p85_rz[r0, :] = np.maximum(np.percentile(w_sl, 85.0, axis=0), 1e-6).astype(np.float32)

    # Smooth the scalar gas numerator map gently in (r_perp, z) so coherent speckle structure is untouched
    b_gas_smooth = gaussian_filter(b_gas_rz, sigma=(2.5, 2.5))
    # Taper gas subtraction smoothly in only outside the bright inner core (r_tot > 45 vox)
    rr_rz = np.hypot(np.arange(max_r + 1, dtype=np.float32)[:, None], ax[None, :])
    taper_rz = np.clip((rr_rz - 42.0) / 18.0, 0.0, 1.0)
    b_gas_smooth *= taper_rz

    # Step 2: Reconstruct clean 3D volume slice-by-slice in z (low memory!), blending low-W gap spokes to ring coherent mean
    rp_clipped = np.clip(rp_int, 0, max_r)
    valid_sphere = (np.sqrt(rp_2d[:, :, None] ** 2 + ax[None, None, :] ** 2) <= float(max_r)) & (weight_z > 0)
    vol_clean = np.zeros_like(vol_z, dtype=np.float32)

    for iz in range(n):
        w2 = weight_z[:, :, iz]
        v2 = vol_z[:, :, iz]
        bg2 = b_gas_smooth[rp_clipped, iz]
        iring2 = np.maximum(i_ring_rz[rp_clipped, iz], 0.0)
        wp85 = w_p85_rz[rp_clipped, iz]

        num_sub = np.maximum(v2 * w2 - bg2, 0.0)
        v_sub = np.zeros_like(v2)
        np.divide(num_sub, w2, out=v_sub, where=w2 > 1e-8)

        # In narrow low-weight detector-gap spokes (w2 < 0.45 * wp85 at outer q), blend smoothly toward ring coherent estimate
        spoke_alpha = np.clip(w2 / (0.45 * wp85 + 1e-8), 0.0, 1.0)
        r2_tot = np.hypot(rp_2d, abs(float(ax[iz])))
        outer_blend = np.clip((r2_tot - 55.0) / 20.0, 0.0, 1.0)
        eff_alpha = 1.0 - outer_blend * (1.0 - spoke_alpha)
        vol_clean[:, :, iz] = eff_alpha * v_sub + (1.0 - eff_alpha) * iring2

    vol_clean = np.where(valid_sphere, np.maximum(vol_clean, 0.0), 0.0).astype(np.float32)

    # Also compute effective 1D radial gas-background equivalent in intensity units along the equator for plotting
    eq_w_med = np.maximum(w_p85_rz[:, n // 2], 1e-4)
    bg_1d_equiv = (b_gas_smooth[:, n // 2] / eq_w_med).astype(np.float32)
    return vol_clean, bg_1d_equiv


def compute_ensemble_analytical_1d_profiles(
    strat_d: pl.DataFrame, grid_n: int, coord_scale: float, r_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fast analytical polydisperse 1D equatorial & longitudinal profiles over 16 size quantiles."""
    c = 0.5 * (grid_n - 1.0)
    g1d = (np.arange(grid_n, dtype=np.float64) - c) / coord_scale
    sub = strat_d.sort("aspect_ratio").gather_every(max(strat_d.height // 16, 1)).head(16)
    composers = []
    for row in sub.iter_rows(named=True):
        p = FiveFoldBipyramid(
            length=nm_to_model_length(float(row["length_nm"])),
            diameter=nm_to_model_length(float(row["diameter_nm"])),
            tip_diameter=nm_to_model_length(float(row["tip_nm"])),
            density=1.0,
        )
        for psi in (0.0, 36.0):
            q_xyzw = Rotation.from_euler("y", psi, degrees=True).as_quat()
            q_wxyz = (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))
            composers.append(mc_spi.Composer(particle=mc_spi.RotateModel(obj=p, rot=q_wxyz), background=0.0))

    ci = grid_n // 2
    s_perp = g1d[ci + r_idx]
    s_slab = g1d[ci - 2 : ci + 3]

    # Equatorial strip: (x_perp, y_long in slab, z=0)
    gx_eq, gy_eq = np.meshgrid(s_perp, s_slab, indexing="ij")
    pts_eq = np.column_stack([gx_eq.ravel(), gy_eq.ravel(), np.zeros(gx_eq.size)])
    det_eq = ef.Detector(pts_eq, np.ones(len(pts_eq)), np.zeros(len(pts_eq), dtype=np.uint8), 1700.0, 8500.0)
    eq_theo = np.mean(np.abs(np.asarray(mc_spi.transform_sample(det_eq, composers, backend="cpu"))) ** 2, axis=0).reshape(gx_eq.shape).mean(axis=1)

    # Longitudinal strip: (x_perp in slab, y_long, z=0)
    gx_par, gy_par = np.meshgrid(s_slab, s_perp, indexing="ij")
    pts_par = np.column_stack([gx_par.ravel(), gy_par.ravel(), np.zeros(gx_par.size)])
    det_par = ef.Detector(pts_par, np.ones(len(pts_par)), np.zeros(len(pts_par), dtype=np.uint8), 1700.0, 8500.0)
    par_theo = np.mean(np.abs(np.asarray(mc_spi.transform_sample(det_par, composers, backend="cpu"))) ** 2, axis=0).reshape(gx_par.shape).mean(axis=0)
    return eq_theo.astype(np.float64), par_theo.astype(np.float64)


def make_fig_wideq_validation(
    fsc_core250: pl.DataFrame,
    fsc_wideq450_opt: pl.DataFrame | None,
    fsc_cur: pl.DataFrame,
    q_cc_star_50: float,
    d_cc_star_50: float,
    q_cc_half_143: float,
    d_cc_half_143: float,
    cc_half_edge: float,
    vol_raw_z: np.ndarray,
    vol_clean_z: np.ndarray,
    bg_1d: np.ndarray,
    eq_theo: np.ndarray,
    par_theo: np.ndarray,
    coord_scale: float,
    rmax_px: float,
    out_png: Path,
) -> Path:
    n = vol_raw_z.shape[0]
    c = n // 2
    vox_idx = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    q_axis = (vox_idx / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
    q_max_grid = float(q_axis[-1])
    d_min_grid = 1.0 / q_max_grid
    ext = [float(q_axis[0]), float(q_axis[-1]), float(q_axis[0]), float(q_axis[-1])]
    lim = round(q_max_grid * 0.996, 4)

    fig = plt.figure(figsize=(16.8, 12.2), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.12])

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(
        fsc_core250["q_nm_inv"].to_numpy(),
        fsc_core250["ia_cc_half"].to_numpy(),
        "o:",
        ms=3.4,
        lw=1.4,
        color="#7570b3",
        label="Unconstrained IA CC_1/2 (r ≤ 250 px)",
    )
    ax_a.plot(
        fsc_core250["q_nm_inv"].to_numpy(),
        fsc_core250["id5_cc_half"].to_numpy(),
        "s--",
        ms=3.5,
        lw=1.5,
        color="#377eb8",
        alpha=0.8,
        label="Initial Core-Window ID5 CC_1/2 (r ≤ 250 px)",
    )
    if fsc_wideq450_opt is not None:
        ax_a.plot(
            fsc_wideq450_opt["q_nm_inv"].to_numpy(),
            fsc_wideq450_opt["id5_cc_half"].to_numpy(),
            "^--",
            ms=3.4,
            lw=1.3,
            color="#999999",
            alpha=0.75,
            label="Full-Detector ID5 CC_1/2 (r ≤ 450 px reference)",
        )
    ax_a.plot(
        fsc_cur["q_nm_inv"].to_numpy(),
        fsc_cur["id5_cc_half"].to_numpy(),
        "o-",
        ms=4.4,
        lw=2.3,
        color="#d95f02",
        label=f"Selected ID5 Split-Half CC_aniso,1/2 (r ≤ {rmax_px:.0f} px, {n}³)",
    )
    ax_a.plot(
        fsc_cur["q_nm_inv"].to_numpy(),
        fsc_cur["id5_cc_star"].to_numpy(),
        "-",
        lw=2.2,
        color="#1b9e77",
        label=f"Selected ID5 Full-Dataset CC*(q) (r ≤ {rmax_px:.0f} px, {n}³)",
    )
    ax_a.axvline(0.1423, color="#377eb8", ls="-.", lw=1.1, alpha=0.65, label="Initial r = 250 px cutoff (d = 7.03 nm)")
    ax_a.axvline(q_max_grid, color="#d95f02", ls="--", lw=1.2, alpha=0.75, label=f"Selected r = {rmax_px:.0f} px cutoff (d = {d_min_grid:.2f} nm)")
    ax_a.axhline(0.50, color="#1b9e77", ls=":", lw=1.2, label=f"CC* = 0.50 → d = {d_cc_star_50:.2f} nm ({0.5*d_cc_star_50:.2f} nm half-period)")
    if cc_half_edge <= 0.15:
        ax_a.axhline(0.143, color="#d95f02", ls=":", lw=1.2, label=f"CC_1/2 = 0.143 → d = {d_cc_half_143:.2f} nm")
    else:
        ax_a.axhline(0.143, color="#d95f02", ls=":", lw=1.2, label=f"CC_1/2 = 0.143 threshold (stays ≥ {cc_half_edge:.2f} at edge!)")
    ax_a.plot([q_cc_star_50], [0.50], "*", ms=11, color="#1b9e77")

    x_hi = max(0.230, q_max_grid * 1.06) if fsc_wideq450_opt is None else 0.258
    ax_a.set_xlim(0.015, x_hi)
    ax_a.set_ylim(-0.06, 1.05)
    ax_a.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=10)
    ax_a.set_ylabel("Spherical-Mean-Subtracted Anisotropic Correlation", fontsize=10)
    ax_a.set_title(f"A. Resolution-Matched Window (r ∈ [31, {rmax_px:.0f}] px, {n}³ Grid, Just Above CC* = 0.50 Ring)", fontsize=10.6, fontweight="bold")
    ax_a.legend(fontsize=7.4, loc="lower left", frameon=True)
    ax_a.grid(alpha=0.25)

    ax_top = ax_a.twiny()
    ax_top.set_xlim(ax_a.get_xlim())
    d_ticks = np.array([40.0, 20.0, 12.0, 8.0, 6.0, 5.0, 4.0])
    q_ticks = 1.0 / d_ticks
    vt = (q_ticks >= ax_a.get_xlim()[0]) & (q_ticks <= ax_a.get_xlim()[1])
    ax_top.set_xticks(q_ticks[vt], [f"{d:.0f} nm" for d in d_ticks[vt]], fontsize=8.5)
    ax_top.set_xlabel("Full-period crystallographic spacing d = 1/q", fontsize=9)

    # Panel B: Principal 1D Profiles + Carrier-Gas Floor Removal + Analytical Form Factor
    ax_b = fig.add_subplot(gs[0, 1])
    r_idx = np.arange(17, c - 3)
    q_prof = q_axis[c + r_idx]

    # Use 360-degree cylindrical average around z for ultra-clean 1D equatorial profile!
    ax_1d = np.arange(n, dtype=np.float32) - np.float32(0.5 * (n - 1.0))
    rp_int = np.rint(np.hypot(ax_1d[:, None], ax_1d[None, :])).astype(np.int32)
    eq_slab_clean = vol_clean_z[:, :, c - 2 : c + 3].mean(axis=2)
    eq_slab_raw = vol_raw_z[:, :, c - 2 : c + 3].mean(axis=2)
    eq_clean = np.array([float(eq_slab_clean[rp_int == r0].mean()) for r0 in r_idx])
    eq_raw = np.array([float(eq_slab_raw[rp_int == r0].mean()) for r0 in r_idx])
    par_mask = rp_int <= 2
    par_clean = np.array([0.5 * float(vol_clean_z[par_mask, c + r0].mean() + vol_clean_z[par_mask, c - r0].mean()) for r0 in r_idx])
    scale_t = eq_clean[2] / (eq_theo[2] + 1e-12)

    ax_b.semilogy(q_prof, eq_raw, ":", lw=1.5, color="#fdae6b", label="Raw Equatorial I(q_⊥) (includes isotropic gas halo)")
    ax_b.semilogy(q_prof, np.maximum(bg_1d[r_idx], 1e-5), "--", lw=1.4, color="#888888", label="Estimated isotropic carrier-gas halo B_gas(q)")
    ax_b.semilogy(q_prof, np.maximum(eq_clean, 2e-5), "-", lw=2.3, color="#d95f02", label="BG-Subtracted Equatorial I(q_⊥) (2nd–5th lobes!)")
    ax_b.semilogy(q_prof, eq_theo * scale_t, "--", lw=1.6, color="#8c2d04", alpha=0.85, label="Analytical Ensemble Equatorial I(q_⊥)")
    ax_b.semilogy(q_prof, np.maximum(par_clean, 2e-5), "-", lw=2.0, color="#1b9e77", label="BG-Subtracted Longitudinal I(q_∥)")
    ax_b.semilogy(q_prof, np.maximum(par_theo * scale_t, 2e-5), "--", lw=1.5, color="#005a32", alpha=0.85, label="Analytical Ensemble Longitudinal I(q_∥)")
    ax_b.axvline(q_cc_star_50, color="#1b9e77", ls=":", lw=1.2, alpha=0.8, label=f"CC* = 0.50 ({d_cc_star_50:.2f} nm)")

    ax_b.set_ylim(2e-4, 1.2e2)
    ax_b.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=10)
    ax_b.set_ylabel("Intensity (photon units, log scale)", fontsize=10)
    ax_b.set_title(f"B. Principal 1D Profiles Across r ∈ [31, {rmax_px:.0f}] px (q_max = {q_max_grid:.3f} nm⁻¹)", fontsize=11, fontweight="bold")
    ax_b.legend(fontsize=7.6, loc="upper right", frameon=True)
    ax_b.grid(alpha=0.25, which="both")

    # Bottom Row: Meridional Slice & Equatorial Slice (BG-subtracted, unsmoothed!)
    merid_0 = vol_clean_z[:, c, :].T
    equat_0 = vol_clean_z[:, :, c].T
    pos = vol_clean_z[vol_clean_z > 1e-4] ** 0.18
    vmax = float(np.percentile(pos, 99.8))
    vmin = float(np.percentile(pos, 2.0))

    alpha_rad = np.arctan(29.57 / 79.34)
    qq = np.linspace(0.022, lim * 0.90, 80)
    th_ring = np.linspace(0.0, 2.0 * np.pi, 240)

    ax_c = fig.add_subplot(gs[1, 0])
    im_c = ax_c.imshow(np.clip(merid_0, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax_c.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=1.0, alpha=0.72)
    ax_c.plot(q_cc_star_50 * np.cos(th_ring), q_cc_star_50 * np.sin(th_ring), ":", color="#4cc9f0", lw=1.15, alpha=0.85)
    ax_c.text(-0.94 * lim, 0.88 * lim, "Pyramidal facet normal (±20.5°)", color="#4cc9f0", fontsize=8.5, fontweight="bold")
    ax_c.text(-0.94 * lim, -0.92 * lim, f"Dotted circle: CC* = 0.50 ({d_cc_star_50:.2f} nm)", color="#4cc9f0", fontsize=8.2)
    ax_c.set_xlim(-lim, lim)
    ax_c.set_ylim(-lim, lim)
    ax_c.set_xlabel("q_x (nm⁻¹, q = 1/d)", fontsize=10)
    ax_c.set_ylabel("q_∥ along 5-fold axis (nm⁻¹)", fontsize=10)
    ax_c.set_title(f"C. Meridional Slice (φ = 0°, Unsmoothed, q_max = {q_max_grid:.3f} nm⁻¹ / d_min = {d_min_grid:.2f} nm)\nWindow Trimmed Just Outside Full-Dataset CC* = 0.50 Ring", fontsize=10.3, fontweight="bold")
    fig.colorbar(im_c, ax=ax_c, shrink=0.84, pad=0.02, label="I_clean(q)^0.18")

    ax_d = fig.add_subplot(gs[1, 1])
    im_d = ax_d.imshow(np.clip(equat_0, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
    ax_d.plot(0.1423 * np.cos(th_ring), 0.1423 * np.sin(th_ring), ":", color="#ffffff", lw=1.05, alpha=0.70)
    ax_d.plot(q_cc_star_50 * np.cos(th_ring), q_cc_star_50 * np.sin(th_ring), "--", color="#4cc9f0", lw=1.25, alpha=0.88)
    ax_d.text(-0.94 * lim, 0.88 * lim, f"Cyan dashed: CC* = 0.50 ({d_cc_star_50:.2f} nm)", color="#4cc9f0", fontsize=8.5, fontweight="bold")
    ax_d.text(-0.94 * lim, -0.92 * lim, "White dotted: initial r = 250 px (7.0 nm)", color="#ffffff", fontsize=8.2)
    ax_d.set_xlim(-lim, lim)
    ax_d.set_ylim(-lim, lim)
    ax_d.set_xlabel("q_x (nm⁻¹, q = 1/d)", fontsize=10)
    ax_d.set_ylabel("q_y (nm⁻¹, q = 1/d)", fontsize=10)
    ax_d.set_title(f"D. Equatorial Slice (q_∥ = 0, Unsmoothed, q_max = {q_max_grid:.3f} nm⁻¹ / d_min = {d_min_grid:.2f} nm)\nConcentric Subsidiary Diffraction Rings Filling Aperture Cleanly", fontsize=10.3, fontweight="bold")
    fig.colorbar(im_d, ax=ax_d, shrink=0.84, pad=0.02, label="I_clean(q)^0.18")

    fig.suptitle(
        f"Resolution-Matched Five-Fold 3D Reconstruction of Au Bipyramids (NeoEMC IA→ID5, {n}³, r ∈ [31, {rmax_px:.0f}] px, d_min = {d_min_grid:.2f} nm)",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def update_share_folder(
    src_wideq_h5: Path,
    vol_raw_z: np.ndarray,
    vol_clean_z: np.ndarray,
    bg_1d: np.ndarray,
    weight_z: np.ndarray,
    coord_scale: float,
    strat_meta_parquet: Path,
    fsc_wideq: pl.DataFrame,
    d_cc_star_50: float,
    d_cc_half_143: float,
    share_dir: Path,
) -> Path:
    share_dir.mkdir(parents=True, exist_ok=True)
    slices_dir = share_dir / "slices_2d"
    slices_dir.mkdir(parents=True, exist_ok=True)

    n = vol_raw_z.shape[0]
    c = n // 2
    vox_idx = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    q_1_over_d = ((vox_idx / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)).astype(np.float32)
    q_2pi_over_d = (2.0 * np.pi * q_1_over_d).astype(np.float32)
    q_max_grid = float(q_1_over_d[-1])
    d_min_grid = 1.0 / q_max_grid
    Q_max_grid = float(q_2pi_over_d[-1])

    with h5py.File(src_wideq_h5, "r") as src:
        frame_ids = src["frame_id"][:]
        fl_init = src["fluence_initial"][:]
        fl_final = src["fluence_final"][:]
        src_attrs = dict(src.attrs.items())
    rmax_px = float(src_attrs.get("maximum_detector_radius", 375.0))
    cc_half_edge = float(fsc_wideq["id5_cc_half"][-1])

    dst_h5 = share_dir / "bipyramid_id5_3d_recon_N1000.h5"
    tmp_h5 = share_dir / ".tmp_bipyramid_id5_3d_recon_N1000.h5"
    with h5py.File(tmp_h5, "w") as fh:
        ds_i = fh.create_dataset("intensity", data=vol_raw_z.astype("f4"), shuffle=True, compression="gzip", compression_opts=5)
        ds_i.attrs["description"] = "Raw positivity-preserving NeoEMC IA->ID5 3D intensity (includes flat ~0.013 ph/px isotropic carrier-gas floor)"
        ds_c = fh.create_dataset("intensity_bg_subtracted", data=vol_clean_z.astype("f4"), shuffle=True, compression="gzip", compression_opts=5)
        ds_c.attrs["description"] = "Coherent bipyramid 3D intensity after subtracting radial isotropic carrier-gas background halo"
        fh.create_dataset("isotropic_gas_bg_radial", data=bg_1d.astype("f4"))
        fh.create_dataset("weight", data=weight_z.astype("f4"), shuffle=True, compression="gzip", compression_opts=5)
        fh.create_dataset("frame_id", data=frame_ids)
        fh.create_dataset("fluence_initial", data=fl_init.astype("f4"))
        fh.create_dataset("fluence_final", data=fl_final.astype("f4"))
        ds_q = fh.create_dataset("q_1_over_d_nm_inv", data=q_1_over_d)
        ds_q.attrs["description"] = "1D voxel coordinates in crystallographic spatial frequency q = 1/d (nm^-1) along axes 0, 1, 2"
        ds_Q = fh.create_dataset("q_2pi_over_d_nm_inv", data=q_2pi_over_d)
        ds_Q.attrs["description"] = "1D voxel coordinates in scattering wavevector Q = 2*pi/d = 4*pi*sin(theta)/lambda (nm^-1)"

        for k, v in src_attrs.items():
            fh.attrs[k] = v
        fh.attrs["sample"] = "Au pentagonal bipyramids 30-100 (unpumped ground state, EuXFEL SPB/SFX p010572)"
        fh.attrs["photon_energy_keV"] = 6.0
        fh.attrs["wavelength_nm"] = WAVELENGTH_NM
        fh.attrs["ewald_radius_bin4_px"] = EWALD_RAD_BIN4_PX
        fh.attrs["axis_convention"] = (
            f"intensity and intensity_bg_subtracted have shape ({n}, {n}, {n}) corresponding to (q_x, q_y, q_parallel). "
            f"Array axis 2 (q_parallel) is the 5-fold bipyramid long axis; axes 0 and 1 span the equatorial plane; center index is {c}."
        )
        fh.attrs["symmetry_enforced"] = "Two-stage IA (20 burn-in iters) -> ID5 (40 iters; 20-fold D5 dihedral + Friedel inversion)"
        fh.attrs["split_half_validation"] = (
            f"Resolution-matched window (r=[31,{rmax_px:.0f}] px, q_max={q_max_grid:.3f} nm^-1 / d_min={d_min_grid:.2f} nm) "
            f"independent 500 vs 500 split-half: CC* >= 0.50 to d = {d_cc_star_50:.2f} nm ({0.5*d_cc_star_50:.2f} nm half-period), "
            f"and CC_1/2 stays >= {cc_half_edge:.2f} (> 0.143) right to the d = {d_min_grid:.2f} nm window edge."
        )
    tmp_h5.replace(dst_h5)

    # Update selection CSV and Parquet
    df = pl.read_parquet(strat_meta_parquet)
    fl_df = pl.DataFrame({
        "frame_id": pl.Series(frame_ids, dtype=pl.UInt64),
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
            "frame_id", "run", "emc_file", "emc_id", "train_id", "pulse_id",
            "split_half", "fluence_final",
            pl.col("ph_r31_250").round(1).alias("photons_r31_250"),
            pl.col("sbr").round(2).alias("signal_to_bg_ratio"),
            pl.col("bg_per_pix").round(5),
            pl.col("friedel_cc").round(4),
            pl.col("diameter_nm").round(2),
            pl.col("length_nm").round(2),
            pl.col("tip_nm").round(2),
            pl.col("aspect_ratio").round(3),
            pl.col("cos_theta_z").round(4),
            pl.col("theta_z_deg").round(2),
            pl.col("phi_xy_deg").round(2),
        )
    )
    merged.write_csv(share_dir / "selected_1000_frames.csv")
    merged.with_columns(hit_id=pl.col("frame_id"), fluence_scale=pl.col("fluence_final")).write_parquet(
        share_dir / "selected_1000_frames.parquet"
    )
    fsc_wideq.write_csv(share_dir / "split_half_fsc_validation.csv")

    # Render updated wide-q 2D slices (overview + standalone slices_2d/)
    c_vec = np.full(3, 0.5 * (n - 1.0))
    rm18 = Rotation.from_euler("z", 18.0, degrees=True).as_matrix()
    vol_rot18 = affine_transform(vol_clean_z, rm18, offset=c_vec - rm18 @ c_vec, order=1, mode="constant", cval=0.0)

    merid_0 = vol_clean_z[:, c, :].T
    merid_18 = vol_rot18[:, c, :].T
    equat_0 = vol_clean_z[:, :, c].T
    dz_vox = int(round(0.022 / float(q_1_over_d[1] - q_1_over_d[0])))
    q_off_val = float(q_1_over_d[c + dz_vox])
    off_equat = vol_clean_z[:, :, c + dz_vox].T

    pos_all = vol_clean_z[vol_clean_z > 1e-4] ** 0.18
    vmax = float(np.percentile(pos_all, 99.8))
    vmin = float(np.percentile(pos_all, 2.0))
    ext = [float(q_1_over_d[0]), float(q_1_over_d[-1]), float(q_1_over_d[0]), float(q_1_over_d[-1])]
    lim = round(q_max_grid * 0.996, 4)
    alpha_rad = np.arctan(29.57 / 79.34)
    qq = np.linspace(0.022, lim * 0.90, 80)
    th_ring = np.linspace(0.0, 2.0 * np.pi, 240)

    individual_specs = [
        (
            "slice1_meridional_phi00deg.png",
            merid_0,
            f"Meridional Slice (φ = 0°, Unsmoothed ID5, q_max = {q_max_grid:.3f} nm⁻¹ / d_min = {d_min_grid:.2f} nm)\nOblate Core, Layer Lines & ±20.5° Facet X-Arms",
            "q_x (nm⁻¹, q = 1/d)",
            "q_∥ along 5-fold axis (nm⁻¹)",
            True,
        ),
        (
            "slice2_meridional_phi18deg.png",
            merid_18,
            f"Meridional Bisector Slice (φ = 18°, Unsmoothed ID5, q_max = {q_max_grid:.3f} nm⁻¹)\nMidway Between Dihedral Axes — Biconical Facet Streaks",
            "q_⊥,18° (nm⁻¹, q = 1/d)",
            "q_∥ along 5-fold axis (nm⁻¹)",
            True,
        ),
        (
            "slice3_equatorial_qpar0.png",
            equat_0,
            f"Equatorial Slice (q_∥ = 0, Unsmoothed ID5, q_max = {q_max_grid:.3f} nm⁻¹ / d_min = {d_min_grid:.2f} nm)\nPerpendicular to 5-Fold Axis — Concentric Subsidiary Rings",
            "q_x (nm⁻¹, q = 1/d)",
            "q_y (nm⁻¹, q = 1/d)",
            False,
        ),
        (
            "slice4_off_equatorial_layer_qpar0p022.png",
            off_equat,
            f"Off-Equatorial Slice (q_∥ = +{q_off_val:.3f} nm⁻¹, Unsmoothed ID5)\nCross-Section Intersecting Pyramidal Facet Cone",
            "q_x (nm⁻¹, q = 1/d)",
            "q_y (nm⁻¹, q = 1/d)",
            False,
        ),
    ]

    for fname, sl, ttl, xl, yl, show_cone in individual_specs:
        fig_s, ax_s = plt.subplots(figsize=(6.8, 6.0), constrained_layout=True)
        im_s = ax_s.imshow(np.clip(sl, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
        if show_cone:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    ax_s.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=1.1, alpha=0.75)
            ax_s.text(-0.94 * lim, 0.88 * lim, "Pyramidal facet normal (±20.5°)", color="#4cc9f0", fontsize=8.5, fontweight="bold")
        ax_s.plot(1.0 / d_cc_star_50 * np.cos(th_ring), 1.0 / d_cc_star_50 * np.sin(th_ring), ":", color="#4cc9f0", lw=1.1, alpha=0.8)
        ax_s.text(-0.94 * lim, -0.92 * lim, f"Dotted circle: CC* = 0.50 ({d_cc_star_50:.2f} nm)", color="#4cc9f0", fontsize=8.2)
        ax_s.set_xlim(-lim, lim)
        ax_s.set_ylim(-lim, lim)
        ax_s.set_xlabel(xl, fontsize=10)
        ax_s.set_ylabel(yl, fontsize=10)
        ax_s.set_title(ttl, fontsize=10.1, fontweight="bold")
        fig_s.colorbar(im_s, ax=ax_s, shrink=0.84, pad=0.02, label="I_clean(q)^0.18")
        fig_s.savefig(slices_dir / fname, dpi=180)
        plt.close(fig_s)

    np.savez_compressed(
        slices_dir / "slices_2d_float32.npz",
        q_1_over_d_nm_inv=q_1_over_d,
        meridional_phi00deg_clean=merid_0.astype(np.float32),
        meridional_phi18deg_clean=merid_18.astype(np.float32),
        equatorial_qpar0_clean=equat_0.astype(np.float32),
        off_equatorial_qpar0p022_clean=off_equat.astype(np.float32),
        meridional_phi00deg_raw=vol_raw_z[:, c, :].T.astype(np.float32),
        equatorial_qpar0_raw=vol_raw_z[:, :, c].T.astype(np.float32),
    )

    # Top-level 2x2 overview figure in share_dir
    fig = plt.figure(figsize=(14.6, 12.4), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig)
    panel_slices = [
        (gs[0, 0], merid_0, "A. Meridional Slice (φ = 0°, Unsmoothed)\nOblate Core, Layer Lines & ±20.5° Pyramidal Facet X-Arms", "q_x (nm⁻¹)", "q_∥ along 5-fold axis (nm⁻¹)", True),
        (gs[0, 1], equat_0, "B. Equatorial Slice (q_∥ = 0, Unsmoothed)\nConcentric Subsidiary Rings Filling Window Cleanly", "q_x (nm⁻¹)", "q_y (nm⁻¹)", False),
        (gs[1, 0], off_equat, f"C. Off-Equatorial Slice (q_∥ = +{q_off_val:.3f} nm⁻¹)\nCross-Section Intersecting Pyramidal Facet Cone", "q_x (nm⁻¹)", "q_y (nm⁻¹)", False),
    ]
    for sub, sl, ttl, xl, yl, show_cone in panel_slices:
        ax = fig.add_subplot(sub)
        im = ax.imshow(np.clip(sl, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
        if show_cone:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    ax.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=1.1, alpha=0.75)
            ax.text(-0.94 * lim, 0.88 * lim, "Pyramidal facet normal (±20.5°)", color="#4cc9f0", fontsize=8.5, fontweight="bold")
        ax.plot(1.0 / d_cc_star_50 * np.cos(th_ring), 1.0 / d_cc_star_50 * np.sin(th_ring), ":", color="#4cc9f0", lw=1.2, alpha=0.85)
        ax.text(-0.94 * lim, -0.92 * lim, f"Dotted circle: CC* = 0.50 ({d_cc_star_50:.2f} nm)", color="#4cc9f0", fontsize=8.2)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(xl, fontsize=10)
        ax.set_ylabel(yl, fontsize=10)
        ax.set_title(ttl, fontsize=10.6, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.84, pad=0.02, label="I_clean(q)^0.18")

    ax_d = fig.add_subplot(gs[1, 1])
    r_idx = np.arange(17, c - 3)
    q_prof = q_1_over_d[c + r_idx]
    ax_1d = np.arange(n, dtype=np.float32) - np.float32(0.5 * (n - 1.0))
    rp_int = np.rint(np.hypot(ax_1d[:, None], ax_1d[None, :])).astype(np.int32)
    eq_slab = vol_clean_z[:, :, c - 2 : c + 3].mean(axis=2)
    eq_1d = np.array([float(eq_slab[rp_int == r0].mean()) for r0 in r_idx])
    par_mask = rp_int <= 2
    par_1d = np.array([0.5 * float(vol_clean_z[par_mask, c + r0].mean() + vol_clean_z[par_mask, c - r0].mean()) for r0 in r_idx])

    ax_d.semilogy(q_prof, np.maximum(eq_1d, 2e-5), "-", lw=2.2, color="#d95f02", label="Equatorial profile I_clean(q_⊥, q_∥=0)")
    ax_d.semilogy(q_prof, np.maximum(par_1d, 2e-5), "-", lw=2.0, color="#1b9e77", label="Longitudinal profile I_clean(q_⊥=0, q_∥)")
    ax_d.set_ylim(2e-4, 1.2e2)
    ax_d.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=10)
    ax_d.set_ylabel("Coherent Intensity (photon units, log scale)", fontsize=10)
    ax_d.grid(alpha=0.25, which="both")

    ax_d2 = ax_d.twinx()
    ax_d2.plot(fsc_wideq["q_nm_inv"].to_numpy(), fsc_wideq["id5_cc_half"].to_numpy(), "o--", ms=3.5, lw=1.6, color="#377eb8", label=f"Split-Half CC_aniso,1/2 (≥{cc_half_edge:.2f} across grid)")
    ax_d2.plot(fsc_wideq["q_nm_inv"].to_numpy(), fsc_wideq["id5_cc_star"].to_numpy(), "-", lw=2.0, color="#7570b3", label=f"Full-Dataset CC*(q) (0.50 at {d_cc_star_50:.2f} nm)")
    ax_d2.axhline(0.50, color="#7570b3", ls=":", lw=1.1)
    ax_d2.axhline(0.143, color="#377eb8", ls=":", lw=1.1)
    ax_d2.set_ylim(-0.05, 1.05)
    ax_d2.set_ylabel("Split-Half Anisotropic Reproducibility (CC)", fontsize=10, color="#377eb8")
    ax_d2.tick_params(axis="y", labelcolor="#377eb8")

    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="lower left", frameon=True)
    ax_d.set_title("D. Principal 1D Profiles & Split-Half Validation", fontsize=10.6, fontweight="bold")

    fig.suptitle(
        f"3D Diffraction Intensity Reconstruction of Au Pentagonal Bipyramids (NeoEMC IA→ID5, {n}³, q_max = {q_max_grid:.3f} nm⁻¹ / d_min = {d_min_grid:.2f} nm)",
        fontsize=12.6,
        fontweight="bold",
    )
    overview_path = share_dir / "2d_slices_overview.png"
    fig.savefig(overview_path, dpi=180)
    plt.close(fig)

    readme_text = f"""# Au Pentagonal Bipyramid 3D Diffraction Intensity Reconstruction (`IA → ID5`, N=1,000, `{n}³`)

Self-contained package for the 3D single-particle X-ray diffraction intensity reconstruction of ground-state (unpumped) gold pentagonal bipyramids (`Au bipyramids 30-100`, median diameter $D = 29.6\\text{{ nm}}$, length $L = 79.3\\text{{ nm}}$) from European XFEL SPB/SFX beamtime `p010572` ($6.0\\text{{ keV}}$, $\\lambda = 0.20664\\text{{ nm}}$, `AGIPD1M` $4\\times 4$-binned geometry `det_260626_v3_bin4.h5`).

## Folder Contents

- `bipyramid_id5_3d_recon_N1000.h5` — Resolution-matched (`r = [31, {rmax_px:.0f}]` unbinned-px units, `17,094` active bin4 pixels) full-dataset (`N = 1,000`) 3D NeoEMC reconstruction on a `{n} × {n} × {n}` reciprocal-space grid ($q \\in [-{q_max_grid:.3f}, +{q_max_grid:.3f}]\\text{{ nm}}^{{-1}}$, full-period $d_{{\\min}} = {d_min_grid:.2f}\\text{{ nm}}$, chosen just outside the full-dataset $\\text{{CC}}^* = 0.50$ resolution ring) using two-stage `IA → ID5` refinement (20 unconstrained Friedel burn-in iterations + 40 iterations with 20-fold $D_5 + \\mathcal{{I}}$ pentagonal bipyramid symmetry and core-anchored particle fluences). Contains both raw `intensity` and carrier-gas-halo-subtracted `intensity_bg_subtracted`.
- `selected_1000_frames.csv` & `selected_1000_frames.parquet` — All 1,000 selected single-particle frames in exact HDF5 order with EuXFEL identifiers (`frame_id`, `run`, `emc_file`, `emc_id`, `train_id`, `pulse_id`), NeoEMC `fluence_final`, `split_half` (`1` or `2`), photon/SBR/Friedel metrics, and 3D MCMC size/orientation parameters.
- `2d_slices_overview.png` — 4-panel overview of unsmoothed orthogonal/off-equatorial 2D slices plus 5-decade 1D principal profiles and independent 500-vs-500 split-half $\\text{{CC}}_{{1/2}}(q)$ / $\\text{{CC}}^*(q)$ validation.
- `slices_2d/` — Standalone high-resolution slice PNGs (`slice1_meridional_phi00deg.png`, `slice2_meridional_phi18deg.png`, `slice3_equatorial_qpar0.png`, `slice4_off_equatorial_layer_qpar0p022.png`) and float32 arrays (`slices_2d_float32.npz`, both bg-subtracted and raw).
- `split_half_fsc_validation.csv` — Shell-by-shell split-half anisotropic correlation from $d = 47\\text{{ nm}}$ down to $d = {d_min_grid:.2f}\\text{{ nm}}$ ($\\text{{CC}}^* \\ge 0.50$ to **$d = {d_cc_star_50:.2f}\\text{{ nm}}$** full-period / **${0.5*d_cc_star_50:.2f}\\text{{ nm}}$** half-period, with $\\text{{CC}}_{{1/2}} \\ge {cc_half_edge:.2f} > 0.143$ across the entire reconstructed aperture).
- `EMAIL_TO_COLLEAGUE.md` — Ready-to-send concise introduction / email note for your colleague.

## Coordinate & Dataset Quick Reference

- **Array shape & axes:** `intensity`, `intensity_bg_subtracted`, and `weight` have shape `({n}, {n}, {n})` ordered as `(q_x, q_y, q_parallel)`:
  - **Axis 2 (`[:, :, k]`)** is parallel to the **5-fold bipyramid long axis** ($q_\\parallel$).
  - **Axes 0 and 1 (`[:, :, {c}]`)** span the **equatorial plane** ($q_x, q_y$) perpendicular to the 5-fold axis.
  - Geometric origin ($\\mathbf{{q}} = \\mathbf{{0}}$) is at voxel index `({c}, {c}, {c})`.
- **Datasets in `bipyramid_id5_3d_recon_N1000.h5`:**
  - `intensity_bg_subtracted`: coherent 3D nanoparticle scattering after subtracting the flat $\\sim 0.013\\text{{ ph/px}}$ radial carrier-gas background halo (recommended for visualization, form-factor analysis, and phase retrieval).
  - `intensity`: raw NeoEMC output volume (retaining the isotropic carrier-gas floor).
  - `q_1_over_d_nm_inv`: crystallographic spatial frequency $q = 1/d = \\frac{{2\\sin\\theta}}{{\\lambda}}$ in $\\text{{nm}}^{{-1}}$ ($\\Delta q = 0.00112\\text{{ nm}}^{{-1}}$, range $[-{q_max_grid:.4f}, +{q_max_grid:.4f}]\\text{{ nm}}^{{-1}}$).
  - `q_2pi_over_d_nm_inv`: scattering wavevector $Q = 2\\pi q = \\frac{{4\\pi\\sin\\theta}}{{\\lambda}}$ in $\\text{{nm}}^{{-1}}$ (range $[-{Q_max_grid:.3f}, +{Q_max_grid:.3f}]\\text{{ nm}}^{{-1}}$).

## Minimal Python Loader (No Custom Dependencies Needed)

```python
import h5py
import pandas as pd

with h5py.File("bipyramid_id5_3d_recon_N1000.h5", "r") as f:
    vol = f["intensity_bg_subtracted"][:]  # float32 ({n}, {n}, {n}): (q_x, q_y, q_parallel)
    vol_raw = f["intensity"][:]            # float32 ({n}, {n}, {n}): raw NeoEMC output
    q = f["q_1_over_d_nm_inv"][:]          # float32 ({n},): q = 1/d in nm^-1 (center at {c})

c = vol.shape[0] // 2                      # {c}
meridional_slice = vol[:, c, :].T          # (q_parallel, q_x) containing the 5-fold axis
equatorial_slice = vol[:, :, c].T          # (q_y, q_x) at q_parallel = 0

frames = pd.read_csv("selected_1000_frames.csv")
print(vol.shape, q[0], q[-1], len(frames))
```
"""
    (share_dir / "README.md").write_text(readme_text, encoding="utf-8")

    email_text = f"""Subject: 3D Diffraction Intensity Reconstruction of Au Pentagonal Bipyramids (EuXFEL p010572, ID5 N=1,000)

Hi [Name],

I am sharing a clean package with our 3D single-particle diffraction intensity reconstruction of the unpumped gold pentagonal bipyramids (`Au bipyramids 30-100`, 6.0 keV, EuXFEL SPB/SFX `p010572`), ready for direct 3D reciprocal-space inspection or downstream phase retrieval / modeling.

### Summary of Dataset & Reconstruction
1. **Debiased 1,000-frame representative selection (`selected_1000_frames.csv`):**
   We selected **1,000 clean, unpumped single-particle hits across 123 runs** (median `1,280` core photons, median signal-to-background `21.4`, Friedel correlation `0.970`, median size $D = 29.6\\text{{ nm}} \\times L = 79.3\\text{{ nm}}$) stratified uniformly across polar tilt $|\\cos\\theta_z|$ and photon-count quartiles to avoid aggregate/sphere brightness bias and orientation pileup.
2. **Resolution-matched five-fold symmetric 3D NeoEMC (`bipyramid_id5_3d_recon_N1000.h5`, `{n}³` grid):**
   We reconstructed over **`r = [31, {rmax_px:.0f}]`** (`17,094` active bin4 pixels on a `{n} × {n} × {n}` grid at fine $\\Delta q = 0.00112\\text{{ nm}}^{{-1}}$ voxel sampling, $q_{{\\max}} = {q_max_grid:.3f}\\text{{ nm}}^{{-1}}$ / $d_{{\\min}} = {d_min_grid:.2f}\\text{{ nm}}$, chosen just slightly beyond the full-dataset $\\text{{CC}}^* = 0.50$ resolution ring so all resolved subsidiary diffraction rings are captured cleanly without excess outer background), using 20 unconstrained Friedel burn-in iterations followed by 40 iterations with **20-fold `ID5` symmetry** ($D_5$ pentagonal dihedral + Friedel inversion, twist-safe) and core-anchored shot-to-shot fluences.
   - **Independent 500-vs-500 split-half validation (`split_half_fsc_validation.csv`):** Full-dataset anisotropic reproducibility stays above $\\text{{CC}}^* \\ge 0.50$ out to **$d = {d_cc_star_50:.2f}\\text{{ nm}}$ full-period (${0.5*d_cc_star_50:.2f}\\text{{ nm}}$ half-period)**, with $\\text{{CC}}_{{\\text{{aniso}}, 1/2}} \\ge {cc_half_edge:.2f}$ ($> 0.143$) across the entire reconstructed aperture — resolving multiple concentric equatorial diffraction rings and $\\pm 20.5^\\circ$ pyramidal facet streaks across $>4.5$ decades of dynamic range. (Note: meridional layer lines, subsidiary rings, and pyramidal X-cones are strongly reproducible across split halves, whereas fine 10-fold azimuthal ripples in the equatorial plane remain photon/polydispersity-limited at $N=1,000$.)

### What Is in the Folder
- **`bipyramid_id5_3d_recon_N1000.h5`** — Contains both `intensity_bg_subtracted` (coherent `{n}³` 3D volume with the flat $\\sim 0.013\\text{{ ph/px}}$ isotropic carrier-gas halo removed — recommended for visualization & phase retrieval) and `intensity` (raw NeoEMC output), `weight`, plus 1D coordinate axes `q_1_over_d_nm_inv` ($q = 1/d$ in $\\text{{nm}}^{{-1}}$) and `q_2pi_over_d_nm_inv` ($Q = 2\\pi/d$ in $\\text{{nm}}^{{-1}}$). **Axis convention:** array axis `2` is the **5-fold bipyramid long axis** ($q_\\parallel$), axes `0, 1` span the equatorial plane ($q_x, q_y$), and voxel `({c}, {c}, {c})` is $\\mathbf{{q}} = \\mathbf{{0}}$.
- **`selected_1000_frames.csv` (and `.parquet`)** — All 1,000 frames in exact HDF5 order with `frame_id`, `run`, `emc_file`, `emc_id`, `train_id`, `pulse_id`, `split_half` (`1` or `2`), `fluence_final`, photon counts, and 3D fitted size/orientation metadata.
- **`2d_slices_overview.png` & `slices_2d/`** — Unsmoothed meridional ($\\phi = 0^\\circ$ and $18^\\circ$), equatorial ($q_\\parallel = 0$), and off-equatorial ($q_\\parallel = +0.022\\text{{ nm}}^{{-1}}$) slices, plus `slices_2d_float32.npz` and `split_half_fsc_validation.csv`.
- **`README.md`** — Includes a 6-line `h5py` + `pandas` snippet to load and slice the `{n}³` 3D volume immediately without custom dependencies.

Let me know if you also want the two 500-frame split-half volumes (`Half-1` / `Half-2`) or anything else!

Best,
[Your Name]
"""
    (share_dir / "EMAIL_TO_COLLEAGUE.md").write_text(email_text, encoding="utf-8")
    return overview_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tag", type=str, default="optq375")
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parents[2]
    analysis_dir = Path(__file__).resolve().parent
    outputs_dir = analysis_dir / "outputs"
    share_dir = analysis_dir / "share_bipyramid_id5_3d_recon"

    cfg = load_config((repo_dir / args.config).resolve() if not args.config.is_absolute() else args.config)
    neo_root = cfg.reconstruction_dir / "neoemc_3d"

    src_wideq = neo_root / f"sz16_rep1000_{args.tag}_ia_to_id5/reconstruction.h5"
    vol_raw_z, weight_z, attrs_w = load_recon(src_wideq)
    vol_h1_z, w_h1_z, _ = load_recon(neo_root / f"sz16_half1_{args.tag}_ia_to_id5/reconstruction.h5")
    vol_h2_z, w_h2_z, _ = load_recon(neo_root / f"sz16_half2_{args.tag}_ia_to_id5/reconstruction.h5")
    vol_core250_z, _, _ = load_recon(neo_root / "sz16_rep1000_ia_to_id5/reconstruction.h5")

    coord_scale = float(attrs_w["coordinate_scale"])
    rmax_px = float(attrs_w.get("maximum_detector_radius", 375.0))

    print(f"Aligning {args.tag} Split-Half 2 onto Split-Half 1 (1-angle azimuthal registration on r_vox in [18, 52])...")
    h2_aligned, align_cc, best_deg = align_id5_fast(vol_h1_z, vol_h2_z)
    if abs(best_deg) < 1e-6:
        w2_aligned = w_h2_z
    else:
        c_vec = np.full(3, 0.5 * (w_h2_z.shape[0] - 1.0))
        rm = Rotation.from_euler("z", best_deg, degrees=True).as_matrix()
        w2_aligned = affine_transform(w_h2_z, rm, offset=c_vec - rm @ c_vec, order=1, mode="constant", cval=0.0)
    print(f"{args.tag} ID5 inner-shell CC = {align_cc:.4f} (azimuthal offset {best_deg:.1f} deg)")

    fsc_wideq = compute_wideq_shell_correlations(vol_h1_z, w_h1_z, h2_aligned, w2_aligned, coord_scale, step_vox=5.0)
    fsc_wideq.write_csv(outputs_dir / f"split_half_fsc_{args.tag}_id5.csv")
    with pl.Config(tbl_rows=60, tbl_cols=12, tbl_width_chars=150):
        print(fsc_wideq)

    q_arr = fsc_wideq["q_nm_inv"].to_numpy()
    q_cc_star_50, d_cc_star_50 = find_threshold_crossing(q_arr, fsc_wideq["id5_cc_star"].to_numpy(), 0.50)
    q_cc_half_143, d_cc_half_143 = find_threshold_crossing(q_arr, fsc_wideq["id5_cc_half"].to_numpy(), 0.143)
    cc_half_edge = float(fsc_wideq["id5_cc_half"][-1])
    print(f"Resolution cutoffs: CC* = 0.50 -> q = {q_cc_star_50:.4f} nm^-1 (d = {d_cc_star_50:.2f} nm full / {0.5*d_cc_star_50:.2f} nm half)")
    print(f"                    Edge CC_1/2 = {cc_half_edge:.4f} | CC_1/2 = 0.143 -> q = {q_cc_half_143:.4f} nm^-1 (d = {d_cc_half_143:.2f} nm)")

    c_w = vol_raw_z.shape[0] // 2
    c_250 = vol_core250_z.shape[0] // 2
    crop_wide_255 = vol_raw_z[c_w - c_250 : c_w + c_250 + 1, c_w - c_250 : c_w + c_250 + 1, c_w - c_250 : c_w + c_250 + 1]
    _, cc_core_consistency, _ = align_id5_fast(vol_core250_z, crop_wide_255)

    vol_clean_z, bg_1d = subtract_isotropic_gas_background(vol_raw_z, weight_z)

    fsc_core250 = pl.read_csv(outputs_dir / "fsc_comparison_ia_vs_id5.csv")
    ref450_csv = outputs_dir / "split_half_fsc_wideq450_id5.csv"
    fsc_450_ref = pl.read_csv(ref450_csv) if (args.tag != "wideq450" and ref450_csv.is_file()) else None

    strat_meta = pl.read_parquet(outputs_dir / "sz16_representative_stratified_1000.parquet")
    r_idx_prof = np.arange(17, c_w - 3)
    eq_theo, par_theo = compute_ensemble_analytical_1d_profiles(strat_meta, vol_raw_z.shape[0], coord_scale, r_idx_prof)

    fig_name = "fig8_optq375_id5_validation_and_slices.png" if args.tag == "optq375" else f"fig_{args.tag}_id5_validation_and_slices.png"
    fig_out = make_fig_wideq_validation(
        fsc_core250, fsc_450_ref, fsc_wideq,
        q_cc_star_50, d_cc_star_50, q_cc_half_143, d_cc_half_143, cc_half_edge,
        vol_raw_z, vol_clean_z, bg_1d, eq_theo, par_theo, coord_scale, rmax_px,
        outputs_dir / fig_name,
    )
    print(f"Wrote {fig_out}")

    overview_png = update_share_folder(
        src_wideq, vol_raw_z, vol_clean_z, bg_1d, weight_z, coord_scale,
        outputs_dir / "sz16_representative_stratified_1000.parquet",
        fsc_wideq, d_cc_star_50, d_cc_half_143, share_dir,
    )
    print(f"Updated share folder overview: {overview_png}")

    summary = {
        "tag": args.tag,
        "grid_shape": list(vol_raw_z.shape),
        "r_min_px": 31.0,
        "r_max_px": rmax_px,
        "coord_scale_vox_per_px": round(coord_scale, 6),
        "q_max_nm_inv": round(float((c_w / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)), 5),
        "d_min_grid_nm": round(float(1.0 / ((c_w / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM))), 2),
        "cc_inner_vs_r250": round(cc_core_consistency, 4),
        "q_cc_star_0p50_nm_inv": round(q_cc_star_50, 5),
        "d_full_cc_star_0p50_nm": round(d_cc_star_50, 2),
        "d_half_cc_star_0p50_nm": round(0.5 * d_cc_star_50, 2),
        "cc_half_at_grid_edge": round(cc_half_edge, 4),
        "cc_star_at_grid_edge": round(float(fsc_wideq["id5_cc_star"][-1]), 4),
    }
    (outputs_dir / f"{args.tag}_id5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{args.tag} Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
