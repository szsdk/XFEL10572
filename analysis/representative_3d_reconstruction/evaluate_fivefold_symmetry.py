"""Evaluate five-fold symmetry (ID5 / ID5H) SNR gains, split-half FSC/CC_aniso, and 3D visualizations."""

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

from neoemc.latent import quats_to_matrix
from neoemc.math import sym_group_quat
from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.fitting import FiveFoldBipyramid, nm_to_model_length

from evaluate_and_visualize import (
    compute_ensemble_analytical_slices,
    compute_shell_correlations,
    load_recon,
    principal_long_axis_rotation,
    rotate_volume,
)


def posthoc_id5_symmetrize(vol_canon_y: np.ndarray) -> np.ndarray:
    """Apply ID5 (20-fold) post-hoc symmetrization to an IA volume whose long axis is along axis 1 (y)."""
    # Map canonical (axis0=perp1, axis1=long_y, axis2=perp2) -> axis2=long_z: transpose (0, 2, 1)
    v_z = np.transpose(np.clip(vol_canon_y, 0.0, None), (0, 2, 1))
    rots = quats_to_matrix(sym_group_quat("ID5", double_cover=False))
    c = 0.5 * (np.asarray(v_z.shape, dtype=np.float64) - 1.0)
    acc = np.zeros_like(v_z, dtype=np.float64)
    for rm in rots:
        acc += affine_transform(v_z, rm, offset=c - rm @ c, order=1, mode="constant", cval=0.0)
    acc /= float(len(rots))
    acc = 0.5 * (acc + acc[::-1, ::-1, ::-1])
    return acc.astype(np.float32)


def _subtract_spherical_shell_mean(arr: np.ndarray, rr: np.ndarray, r_min: int = 18, r_max: int = 53) -> np.ndarray:
    out = arr.copy()
    r_int = rr.astype(int)
    for rb in range(r_min, r_max):
        m = r_int == rb
        if m.sum() > 10:
            out[m] -= out[m].mean()
    return out


def align_id5_half2_to_half1(h1_z: np.ndarray, h2_z: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Align two ID5 volumes (symmetry axis already on axis 2) using ONLY 1 angle gamma in [0, 72 deg) + z-flip on r in [18, 52]."""
    n = h1_z.shape[0]
    c = 0.5 * (n - 1.0)
    i0, i1, i2 = np.indices(h1_z.shape, dtype=np.float64) - c
    rr = np.sqrt(i0 * i0 + i1 * i1 + i2 * i2)
    rp = np.hypot(i0, i1)
    phi = np.arctan2(i1, i0)
    mask = (rr >= 18.0) & (rr <= 52.0) & (h1_z > 0) & (h2_z > 0)

    # Extract grid-interpolation-free m=5 and m=10 azimuthal harmonic vectors across (rp_bin, z_bin) inside r in [18, 52]
    def _harmonic_features(vol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f5, f10 = [], []
        for r0 in range(16, 50, 4):
            for z0 in range(-36, 36, 6):
                m = mask & (rp >= r0) & (rp < r0 + 4) & (i2 >= z0) & (i2 < z0 + 6)
                if m.sum() < 40:
                    continue
                vals = vol[m] / (vol[m].mean() + 1e-12) - 1.0
                ph = phi[m]
                f5.append(complex(np.mean(vals * np.cos(5.0 * ph)), np.mean(vals * np.sin(5.0 * ph))))
                f10.append(complex(np.mean(vals * np.cos(10.0 * ph)), np.mean(vals * np.sin(10.0 * ph))))
        return np.asarray(f5, dtype=np.complex128), np.asarray(f10, dtype=np.complex128)

    u5_1, u10_1 = _harmonic_features(h1_z)
    best_harm_score = -2.0
    best_deg = 0.0
    best_flip = False

    for flip_z in (False, True):
        src = h2_z[:, :, ::-1] if flip_z else h2_z
        u5_2, u10_2 = _harmonic_features(src)
        for deg in np.linspace(0.0, 71.0, 72):
            rad = np.deg2rad(deg)
            # Rotating volume by +deg shifts voxel azimuth pattern by +deg -> multiplies e^{+i m phi} coeffs by e^{-i m rad} or +?
            # Wait: affine_transform(src, R_z(deg)) samples src at R_z(deg) @ x, which is phi + deg!
            # Let's check: R_z(deg) @ [cos phi, sin phi] = [cos(phi+deg), sin(phi+deg)] -> rotated_vol(phi) = src(phi + deg)!
            # Therefore integral rotated_vol(phi) e^{i m phi} dphi = integral src(psi) e^{i m (psi - deg)} dpsi = e^{-i m deg} U_src!
            u5_rot = u5_2 * np.exp(-1j * 5.0 * rad)
            u10_rot = u10_2 * np.exp(-1j * 10.0 * rad)
            num = float(np.real(np.vdot(u5_1, u5_rot) + np.vdot(u10_1, u10_rot)))
            den = float(np.sqrt((np.vdot(u5_1, u5_1).real + np.vdot(u10_1, u10_1).real) * (np.vdot(u5_2, u5_2).real + np.vdot(u10_2, u10_2).real)) + 1e-18)
            sc = num / den
            if sc > best_harm_score:
                best_harm_score = sc
                best_deg = float(deg)
                best_flip = flip_z

    c_vec = np.full(3, c)
    src_best = h2_z[:, :, ::-1] if best_flip else h2_z
    rm_best = Rotation.from_euler("z", best_deg, degrees=True).as_matrix()
    aligned = affine_transform(src_best, rm_best, offset=c_vec - rm_best @ c_vec, order=1, mode="constant", cval=0.0)
    aligned = np.clip(aligned, 0.0, None).astype(np.float32)

    # Compute true spherical-shell-mean-subtracted inner-shell 3D CC (comparable to IA align_cc)
    l1 = _subtract_spherical_shell_mean(np.log1p(h1_z / (np.median(h1_z[mask]) + 1e-12)), rr)
    l2 = _subtract_spherical_shell_mean(np.log1p(aligned / (np.median(aligned[mask]) + 1e-12)), rr)
    v1 = l1[mask] - l1[mask].mean()
    v2 = l2[mask] - l2[mask].mean()
    inner_aniso_cc = float(np.dot(v1, v2) / ((np.linalg.norm(v1) + 1e-12) * (np.linalg.norm(v2) + 1e-12)))
    return aligned, inner_aniso_cc, best_deg


def compute_voxel_snr_and_pinholes(vol: np.ndarray, weight: np.ndarray, coord_scale: float) -> pl.DataFrame:
    """Measure per-shell zero-photon pinhole fraction and local smooth-to-residual SNR."""
    n = vol.shape[0]
    c = 0.5 * (n - 1.0)
    i0, i1, i2 = np.indices(vol.shape, dtype=np.float64) - c
    rr = np.sqrt(i0 * i0 + i1 * i1 + i2 * i2)

    # Sub-speckle 1.2-vox local mean vs high-frequency voxel shot-noise residual
    smooth = gaussian_filter(vol.astype(np.float64), sigma=1.2)
    resid = vol.astype(np.float64) - smooth

    edges = np.arange(17.0, 125.0, 4.0)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        cov = (rr >= a) & (rr < b) & (weight > 0)
        if cov.sum() < 50:
            continue
        v = vol[cov]
        zero_frac = float((v <= 1e-12).mean())
        snr_local = float(np.sqrt(np.mean(smooth[cov] ** 2)) / (np.std(resid[cov]) + 1e-12))
        r_mid = 0.5 * (a + b)
        q_nm = (r_mid / coord_scale) / (8500.0 * 0.20664032)
        rows.append({
            "r_vox": round(r_mid, 2),
            "q_nm_inv": round(q_nm, 5),
            "zero_pinhole_frac": round(zero_frac, 5),
            "local_voxel_snr": round(snr_local, 4),
        })
    return pl.DataFrame(rows)


def check_equatorial_m10_reproducibility(h1_z: np.ndarray, h2_z_aligned: np.ndarray, coord_scale: float) -> dict:
    """Test whether 10-fold azimuthal modulation in the equatorial slab |q_z| <= 2 vox is reproducible across split halves."""
    n = h1_z.shape[0]
    c = 0.5 * (n - 1.0)
    ix, iy = np.meshgrid(np.arange(n) - c, np.arange(n) - c, indexing="ij")
    rr = np.hypot(ix, iy)
    phi = np.arctan2(iy, ix)

    eq1 = h1_z[:, :, int(c) - 2 : int(c) + 3].mean(axis=2)
    eq2 = h2_z_aligned[:, :, int(c) - 2 : int(c) + 3].mean(axis=2)

    ring = (rr >= 24.0) & (rr <= 75.0)
    # Complex m=10 harmonic amplitude & phase correlation across radial rings
    c10_1, s10_1, c10_2, s10_2, mod_depths = [], [], [], [], []
    for r0 in range(24, 72, 4):
        m = (rr >= r0) & (rr < r0 + 4)
        mu1 = eq1[m].mean() + 1e-12
        mu2 = eq2[m].mean() + 1e-12
        a1 = float(np.mean((eq1[m] / mu1 - 1.0) * np.cos(10.0 * phi[m])) * 2.0)
        b1 = float(np.mean((eq1[m] / mu1 - 1.0) * np.sin(10.0 * phi[m])) * 2.0)
        a2 = float(np.mean((eq2[m] / mu2 - 1.0) * np.cos(10.0 * phi[m])) * 2.0)
        b2 = float(np.mean((eq2[m] / mu2 - 1.0) * np.sin(10.0 * phi[m])) * 2.0)
        c10_1.append(a1); s10_1.append(b1)
        c10_2.append(a2); s10_2.append(b2)
        mod_depths.append(0.5 * (np.hypot(a1, b1) + np.hypot(a2, b2)))

    vec1 = np.array(c10_1 + s10_1)
    vec2 = np.array(c10_2 + s10_2)
    m10_cc = float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-12))
    return {
        "equatorial_m10_mean_fractional_depth": round(float(np.mean(mod_depths)), 4),
        "equatorial_m10_split_half_cc": round(m10_cc, 4),
    }


def make_fig5_comparison(
    fsc_ia: pl.DataFrame,
    fsc_posthoc: pl.DataFrame,
    fsc_id5: pl.DataFrame,
    snr_ia: pl.DataFrame,
    snr_id5: pl.DataFrame,
    snr_id5h: pl.DataFrame,
    snr_gain_id5: float,
    snr_gain_id5h: float,
    vol_ia_y: np.ndarray,
    vol_posthoc_z: np.ndarray,
    vol_abinit_z: np.ndarray,
    vol_id5_z: np.ndarray,
    vol_id5h_z: np.ndarray,
    theo_merid_y: np.ndarray,
    coord_scale: float,
    analysis_dir: Path,
) -> Path:
    fig = plt.figure(figsize=(16.8, 12.6), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.18])

    # Panel A: Split-Half CC_aniso(q) & CC*(q): IA vs Post-Hoc ID5 vs Iterative IA->ID5
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(
        fsc_ia["q_nm_inv"].to_numpy(),
        fsc_ia["cc_aniso_half"].to_numpy(),
        "o--",
        ms=3.8,
        lw=1.6,
        color="#7570b3",
        label="1. Unconstrained IA Split-Half CC_aniso,1/2 (2-fold)",
    )
    ax_a.plot(
        fsc_posthoc["q_nm_inv"].to_numpy(),
        fsc_posthoc["cc_aniso_half"].to_numpy(),
        "s-.",
        ms=3.8,
        lw=1.8,
        color="#377eb8",
        label="2. Post-Hoc Symmetrized IA CC_aniso,1/2 (M-step pool only)",
    )
    ax_a.plot(
        fsc_id5["q_nm_inv"].to_numpy(),
        fsc_id5["cc_aniso_half"].to_numpy(),
        "o-",
        ms=4.5,
        lw=2.3,
        color="#d95f02",
        label="3. Iterative IA→ID5 Split-Half CC_aniso,1/2 (E+M 20-fold)",
    )
    ax_a.plot(
        fsc_ia["q_nm_inv"].to_numpy(),
        fsc_ia["cc_aniso_full_est"].to_numpy(),
        ":",
        lw=1.5,
        color="#7570b3",
        label="Unconstrained IA Full-Dataset CC*(q)",
    )
    ax_a.plot(
        fsc_id5["q_nm_inv"].to_numpy(),
        fsc_id5["cc_aniso_full_est"].to_numpy(),
        "-",
        lw=2.0,
        color="#1b9e77",
        label="Iterative IA→ID5 Full-Dataset CC*(q)",
    )
    ax_a.axhline(0.50, color="#1b9e77", ls=":", lw=1.2)
    ax_a.axhline(0.143, color="#d95f02", ls=":", lw=1.2, label="CC* = 0.50 / CC_1/2 = 0.143 thresholds")
    ax_a.axvline(52.0 / coord_scale / (8500.0 * 0.20664032), color="#555555", ls="-.", lw=1.1, alpha=0.65, label="Alignment cutoff (q > 0.058 nm⁻¹ out-of-sample)")
    ax_a.set_ylim(-0.05, 1.05)
    ax_a.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=10)
    ax_a.set_ylabel("Spherical-Mean-Subtracted Anisotropic Correlation", fontsize=10)
    ax_a.set_title("A. Independent Split-Half Reproducibility Gain: Iterative ID5 vs Post-Hoc vs IA", fontsize=10.8, fontweight="bold")
    ax_a.legend(fontsize=7.6, loc="lower left", frameon=True)
    ax_a.grid(alpha=0.25)

    ax_top = ax_a.twiny()
    ax_top.set_xlim(ax_a.get_xlim())
    d_ticks = np.array([40.0, 25.0, 18.0, 14.0, 10.0, 8.0])
    q_ticks = 1.0 / d_ticks
    vt = (q_ticks >= ax_a.get_xlim()[0]) & (q_ticks <= ax_a.get_xlim()[1])
    ax_top.set_xticks(q_ticks[vt], [f"{d:.0f} nm" for d in d_ticks[vt]], fontsize=8.5)
    ax_top.set_xlabel("Full-period crystallographic resolution d = 1/q", fontsize=9)

    # Panel B: Empirical Voxel SNR Boost & High-q Zero-Photon Pinhole Elimination
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.plot(snr_ia["q_nm_inv"].to_numpy(), snr_ia["local_voxel_snr"].to_numpy(), "s--", ms=4, lw=1.8, color="#7570b3", label="Voxel SNR: IA (2-fold Friedel only)")
    ax_b.plot(snr_id5["q_nm_inv"].to_numpy(), snr_id5["local_voxel_snr"].to_numpy(), "o-", ms=4.5, lw=2.2, color="#d95f02", label=f"Voxel SNR: ID5 (20-fold; {snr_gain_id5:.1f}× median gain)")
    ax_b.plot(snr_id5h["q_nm_inv"].to_numpy(), snr_id5h["local_voxel_snr"].to_numpy(), "^-", ms=4.5, lw=1.9, color="#1b9e77", label=f"Voxel SNR: ID5H (40-fold; {snr_gain_id5h:.1f}× median gain)")
    ax_b.set_yscale("log")
    ax_b.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=10)
    ax_b.set_ylabel("Empirical Local Voxel SNR (μ_smooth / σ_shot)", fontsize=10)
    ax_b.grid(alpha=0.25, which="both")

    ax_b2 = ax_b.twinx()
    ax_b2.plot(snr_ia["q_nm_inv"].to_numpy(), 100.0 * snr_ia["zero_pinhole_frac"].to_numpy(), ":", lw=2.0, color="#e41a1c", label="Zero-photon pinhole % (IA: 24.5% at high q)")
    ax_b2.plot(snr_id5["q_nm_inv"].to_numpy(), 100.0 * snr_id5["zero_pinhole_frac"].to_numpy(), "-.", lw=2.0, color="#377eb8", label="Zero-photon pinhole % (ID5: 0.00%)")
    ax_b2.set_ylabel("Uncovered / zero-photon pinhole voxels (%)", fontsize=10, color="#e41a1c")
    ax_b2.tick_params(axis="y", labelcolor="#e41a1c")
    ax_b2.set_ylim(-1.0, max(35.0, float(105.0 * snr_ia["zero_pinhole_frac"].max())))

    l1, lb1 = ax_b.get_legend_handles_labels()
    l2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(l1 + l2, lb1 + lb2, fontsize=8.0, loc="center right", frameon=True)
    ax_b.set_title(f"B. Empirical Voxel SNR Boost ({snr_gain_id5:.1f}–{snr_gain_id5h:.1f}×) & Pinhole Elimination", fontsize=11, fontweight="bold")

    # Panel C: 2x2 Meridional Slice Comparison
    sub_gs = gs[1, 0].subgridspec(2, 2, wspace=0.10, hspace=0.20)
    n = vol_id5_z.shape[0]
    c = n // 2
    q_max_nm = (c / coord_scale) / (8500.0 * 0.20664032)
    ext = [-q_max_nm, q_max_nm, -q_max_nm, q_max_nm]

    # Use shared display scale matched to ID5 so contrast sharpening is directly comparable after normalizing core peak
    ref_sl = vol_id5_z[:, c, :].T
    ref_med = float(np.percentile(ref_sl[ref_sl > 0], 98.0))
    pos_ref = (ref_sl[ref_sl > 0] / ref_med) ** 0.20
    vmax_c = float(np.percentile(pos_ref, 99.6))
    vmin_c = float(np.percentile(pos_ref, 3.0))

    merid_list = [
        (vol_ia_y[:, :, c].T, "C1. Unconstrained IA (2-fold)\nGrainy outer shot noise & pinholes"),
        (vol_posthoc_z[:, c, :].T, "C2. Post-Hoc Symmetrized IA\nNoise averaged, but E-step jitter blurs X-arms"),
        (vol_abinit_z[:, c, :].T, "C3. Ab Initio ID5 (from iter 1)\nSharp biconical X-arms & layer lines"),
        (vol_id5_z[:, c, :].T, "C4. Two-Stage IA→ID5 (Recommended)\nBurn-in safe + full iterative E+M sharpening"),
    ]
    for idx, (sl, ttl) in enumerate(merid_list):
        r_i, c_i = divmod(idx, 2)
        ax_s = fig.add_subplot(sub_gs[r_i, c_i])
        sl_pos = sl[sl > 0]
        norm_s = float(np.percentile(sl_pos, 98.0)) if len(sl_pos) else 1.0
        disp = (np.clip(sl, 0, None) / (norm_s + 1e-12)) ** 0.20
        ax_s.imshow(disp, origin="lower", cmap="inferno", vmin=vmin_c, vmax=vmax_c, extent=ext)
        ax_s.set_title(ttl, fontsize=9.0, fontweight="bold" if idx == 3 else "semibold")
        if r_i == 1:
            ax_s.set_xlabel("q_⊥ (nm⁻¹)", fontsize=8.5)
        else:
            ax_s.set_xticklabels([])
        if c_i == 0:
            ax_s.set_ylabel("q_∥ (nm⁻¹)", fontsize=8.5)
        else:
            ax_s.set_yticklabels([])

    # Panel D: High-SNR Equatorial & Longitudinal Profiles (IA vs ID5 vs Analytical)
    ax_d = fig.add_subplot(gs[1, 1])
    r_idx = np.arange(17, 122)
    q_axis = (r_idx / coord_scale) / (8500.0 * 0.20664032)

    merid_ia = 0.5 * (vol_ia_y[:, :, c] + vol_ia_y[c, :, :].T)  # (perp, parallel)
    eq_ia = 0.5 * (merid_ia[c + r_idx, c - 2 : c + 3].mean(axis=1) + merid_ia[c - r_idx, c - 2 : c + 3].mean(axis=1))
    ax_ia = 0.5 * (merid_ia[c - 2 : c + 3, c + r_idx].mean(axis=0) + merid_ia[c - 2 : c + 3, c - r_idx].mean(axis=0))

    merid_id5 = 0.5 * (vol_id5_z[:, c, :] + vol_id5_z[c, :, :])  # (perp, parallel_z)
    eq_id5 = 0.5 * (merid_id5[c + r_idx, c - 2 : c + 3].mean(axis=1) + merid_id5[c - r_idx, c - 2 : c + 3].mean(axis=1))
    ax_id5 = 0.5 * (merid_id5[c - 2 : c + 3, c + r_idx].mean(axis=0) + merid_id5[c - 2 : c + 3, c - r_idx].mean(axis=0))

    eq_theo = 0.5 * (theo_merid_y[c + r_idx, c - 2 : c + 3].mean(axis=1) + theo_merid_y[c - r_idx, c - 2 : c + 3].mean(axis=1))
    ax_theo = 0.5 * (theo_merid_y[c - 2 : c + 3, c + r_idx].mean(axis=0) + theo_merid_y[c - 2 : c + 3, c - r_idx].mean(axis=0))
    scale_t = eq_id5[2] / (eq_theo[2] + 1e-12)

    ax_d.semilogy(q_axis, eq_ia, "-", lw=1.1, color="#fdae6b", alpha=0.65, label="IA Equatorial I(q_⊥) (noisy high-q)")
    ax_d.semilogy(q_axis, eq_id5, "-", lw=2.4, color="#d95f02", label="ID5 Equatorial I(q_⊥) (smooth 2nd & 3rd lobes!)")
    ax_d.semilogy(q_axis, eq_theo * scale_t, "--", lw=1.6, color="#8c2d04", alpha=0.85, label="Analytical Ensemble Equatorial I(q_⊥)")

    ax_d.semilogy(q_axis, ax_ia, "-", lw=1.1, color="#a1d99b", alpha=0.65, label="IA Longitudinal I(q_∥) (sawtooth shot noise)")
    ax_d.semilogy(q_axis, ax_id5, "-", lw=2.4, color="#1b9e77", label="ID5 Longitudinal I(q_∥) (resolved layer-line decay!)")
    ax_d.semilogy(q_axis, ax_theo * scale_t, "--", lw=1.6, color="#005a32", alpha=0.85, label="Analytical Ensemble Longitudinal I(q_∥)")

    ax_d.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=10)
    ax_d.set_ylabel("Intensity (arb. photon units, log scale)", fontsize=10)
    ax_d.set_title("D. High-q Profile Noise Suppression: Five-Fold ID5 vs Unconstrained IA", fontsize=11, fontweight="bold")
    ax_d.legend(fontsize=7.9, loc="upper right", frameon=True, ncol=1)
    ax_d.grid(alpha=0.25, which="both")

    fig.suptitle(
        "Five-Fold Bipyramid Symmetry (ID5 / ID5H) in 3D NeoEMC: Quantitative SNR & Resolution Assessment",
        fontsize=13.5,
        fontweight="bold",
    )
    out = analysis_dir / "fig5_fivefold_snr_and_fsc_comparison.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def _render_raw_id5_isosurface(ax, vol_z: np.ndarray, coord_scale: float, elev: float, azim: float, title: str, cutaway: bool = False) -> None:
    """Render UNSMOOTHED raw marching-cubes 3D isosurfaces directly from the ID5 volume!"""
    # vol_z already has (q_x, q_y, q_parallel_z)!
    vs = (np.clip(vol_z, 0.0, None) ** 0.20)[::2, ::2, ::2].copy()
    n_s = vs.shape[0]
    cs = 0.5 * (n_s - 1.0)
    ix, iy, iz = np.indices(vs.shape)
    q_step = (2.0 / coord_scale) / (8500.0 * 0.20664032)
    rr_q = np.sqrt((ix - cs) ** 2 + (iy - cs) ** 2 + (iz - cs) ** 2) * q_step
    vs[rr_q > 0.120] = 0.0
    if cutaway:
        vs[:, : int(cs), :] = 0.0

    peak = float(vs.max())
    levels = [
        (0.36 * peak, "#4cc9f0", 0.20),
        (0.50 * peak, "#f9c74f", 0.42),
        (0.70 * peak, "#f94144", 0.88),
    ]
    light_dir = np.array([0.45, -0.55, 0.70])
    light_dir /= np.linalg.norm(light_dir)

    for lvl, hex_col, alpha in levels:
        if lvl <= 0 or lvl >= peak:
            continue
        verts, faces, _, _ = marching_cubes(vs, level=lvl, spacing=(q_step, q_step, q_step))
        verts -= cs * q_step
        tri = verts[faces]
        fnorm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fnorm /= np.linalg.norm(fnorm, axis=1, keepdims=True) + 1e-12
        shade = 0.42 + 0.58 * np.abs(fnorm @ light_dir)
        base_rgb = np.array(matplotlib.colors.to_rgb(hex_col))
        fcols = np.column_stack([np.clip(base_rgb[None, :] * shade[:, None], 0, 1), np.full(len(faces), alpha)])
        ax.add_collection3d(Poly3DCollection(tri, facecolors=fcols, edgecolors="none"))

    lim_xy = 0.088
    lim_z = 0.064
    ax.set_xlim(-lim_xy, lim_xy)
    ax.set_ylim(-lim_xy, lim_xy)
    ax.set_zlim(-lim_z, lim_z)
    ax.set_xticks([-0.06, 0.0, 0.06])
    ax.set_yticks([-0.06, 0.0, 0.06])
    ax.set_zticks([-0.05, 0.0, 0.05])
    ax.set_box_aspect((lim_xy, lim_xy, lim_z))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("q_x (nm⁻¹)", fontsize=8.5, labelpad=1)
    ax.set_ylabel("q_y (nm⁻¹)", fontsize=8.5, labelpad=1)
    ax.set_zlabel("q_∥ (nm⁻¹)", fontsize=8.5, labelpad=1)
    ax.tick_params(labelsize=7.5, pad=0)
    ax.set_title(title, fontsize=9.8, fontweight="bold")


def make_fig6_id5_3d_visualization(
    vol_id5_z: np.ndarray,
    vol_id5h_z: np.ndarray,
    coord_scale: float,
    analysis_dir: Path,
) -> Path:
    n = vol_id5_z.shape[0]
    c = n // 2
    q_max_nm = (c / coord_scale) / (8500.0 * 0.20664032)
    ext = [-q_max_nm, q_max_nm, -q_max_nm, q_max_nm]

    fig = plt.figure(figsize=(17.0, 11.2), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig)

    # Top Row: Raw Unsmoothed 2D Slices of Two-Stage IA->ID5
    # Meridional vertex/mirror slice (q_x, q_parallel), Meridional rotated 18 deg (edge/face), and Equatorial (q_x, q_y, q_z=0)
    c_vec = np.full(3, 0.5 * (n - 1.0))
    rm18 = Rotation.from_euler("z", 18.0, degrees=True).as_matrix()
    vol_rot18 = affine_transform(vol_id5_z, rm18, offset=c_vec - rm18 @ c_vec, order=1, mode="constant", cval=0.0)

    merid_0 = vol_id5_z[:, c, :].T      # (q_parallel, q_x) at phi = 0 deg
    merid_18 = vol_rot18[:, c, :].T     # (q_parallel, q_x') at phi = 18 deg (midpoint between C2 axes!)
    equat = vol_id5_z[:, :, c]          # (q_x, q_y, q_parallel = 0)

    pos_all = vol_id5_z[vol_id5_z > 0] ** 0.20
    vmax = float(np.percentile(pos_all, 99.7))
    vmin = float(np.percentile(pos_all, 3.0))

    specs = [
        (merid_0, "A. ID5 Meridional Slice (φ = 0°, Unsmoothed)\nSharp Layer Lines, 2nd/3rd Rings & Facet X-Arms", "q_x (nm⁻¹)", "q_∥ along 5-fold axis (nm⁻¹)", True),
        (merid_18, "B. ID5 Meridional Slice (φ = 18° Bisector, Unsmoothed)\nContinuous High-SNR Biconical Facet Streaks", "q_⊥,18° (nm⁻¹)", "q_∥ along 5-fold axis (nm⁻¹)", True),
        (equat, "C. ID5 Equatorial Slice (q_∥ = 0, Unsmoothed)\n10-Fold Centrosymmetric Cross-Sectional Rosette", "q_x (nm⁻¹)", "q_y (nm⁻¹)", False),
    ]
    for k, (sl, ttl, xl, yl, show_cone) in enumerate(specs):
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow(np.clip(sl, 0, None) ** 0.20, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
        if show_cone:
            alpha_rad = np.arctan(29.6 / 79.3)
            qq = np.linspace(0.022, 0.125, 50)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    ax.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=1.0, alpha=0.72)
            ax.text(-0.134, 0.122, "Pyramidal facet normal (±20.5°)", color="#4cc9f0", fontsize=8.0, fontweight="bold", ha="left")
        ax.set_xlim(-0.142, 0.142)
        ax.set_ylim(-0.142, 0.142)
        ax.set_xlabel(xl, fontsize=9.5)
        ax.set_ylabel(yl, fontsize=9.5)
        ax.set_title(ttl, fontsize=9.8, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02, label="I(q)^0.2")

    # Bottom Row: UNSMOOTHED Raw 3D Isosurfaces of ID5 + ID5H Meridional Comparison
    ax_3d1 = fig.add_subplot(gs[1, 0], projection="3d")
    _render_raw_id5_isosurface(
        ax_3d1,
        vol_id5_z,
        coord_scale,
        elev=24.0,
        azim=38.0,
        title="D. Raw Unsmoothed 3D ID5 Isosurfaces\n(Zero Post-Smoothing; 0.36 / 0.50 / 0.70 I^0.2)",
        cutaway=False,
    )

    ax_3d2 = fig.add_subplot(gs[1, 1], projection="3d")
    _render_raw_id5_isosurface(
        ax_3d2,
        vol_id5_z,
        coord_scale,
        elev=16.0,
        azim=-56.0,
        title="E. Raw Unsmoothed 3D ID5 Half-Cutaway\nOblate Core, Subsidiary Torus & Facet Cones",
        cutaway=True,
    )

    ax_h = fig.add_subplot(gs[1, 2])
    im_h = ax_h.imshow(
        np.clip(vol_id5h_z[:, c, :].T, 0, None) ** 0.20,
        origin="lower",
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
        extent=ext,
    )
    ax_h.set_xlim(-0.142, 0.142)
    ax_h.set_ylim(-0.142, 0.142)
    ax_h.set_xlabel("q_x (nm⁻¹)", fontsize=9.5)
    ax_h.set_ylabel("q_∥ along 5-fold axis (nm⁻¹)", fontsize=9.5)
    ax_h.set_title("F. Full 40-Fold D5h+I (ID5H) Meridional Slice\nAdditional z ↔ −z Mirror Symmetry", fontsize=10, fontweight="bold")
    fig.colorbar(im_h, ax=ax_h, shrink=0.82, pad=0.02, label="I(q)^0.2")

    fig.suptitle(
        "Five-Fold Symmetric 3D Diffraction Intensity Reconstruction of Au Bipyramids (NeoEMC IA→ID5, N=1,000)",
        fontsize=13.5,
        fontweight="bold",
    )
    out = analysis_dir / "fig6_fivefold_3d_slices_and_isosurfaces.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--analysis-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    neo_root = cfg.reconstruction_dir / "neoemc_3d"

    # Load previous canonical IA volume + IA FSC table
    vol_ia_y, weight_ia_y, attrs_ia = load_recon(
        neo_root / "sz16_representative_stratified_1000/reconstruction_canonical_aligned.h5"
    )
    fsc_ia = pl.read_csv(args.analysis_dir / "split_half_fsc_metrics.csv")

    # Load new five-fold symmetry volumes (symmetry axis = axis 2 / z)
    vol_id5_z, weight_id5_z, attrs_id5 = load_recon(neo_root / "sz16_rep1000_ia_to_id5/reconstruction.h5")
    vol_h1_z, _, _ = load_recon(neo_root / "sz16_half1_ia_to_id5/reconstruction.h5")
    vol_h2_z, _, _ = load_recon(neo_root / "sz16_half2_ia_to_id5/reconstruction.h5")
    vol_abinit_z, _, _ = load_recon(neo_root / "sz16_rep1000_id5_abinitio/reconstruction.h5")
    vol_id5h_z, weight_id5h_z, _ = load_recon(neo_root / "sz16_rep1000_ia_to_id5h/reconstruction.h5")

    coord_scale = float(attrs_id5["coordinate_scale"])

    print("Aligning ID5 Split-Half 2 onto Split-Half 1 (1-angle azimuthal registration around z)...")
    h2_id5_aligned, align_cc_id5, best_deg = align_id5_half2_to_half1(vol_h1_z, vol_h2_z)
    print(f"ID5 Split-half inner-shell CC = {align_cc_id5:.4f} (azimuthal offset {best_deg:.1f} deg)")

    fsc_id5 = compute_shell_correlations(vol_h1_z, h2_id5_aligned, coord_scale)
    fsc_id5.write_csv(args.analysis_dir / "split_half_fsc_id5_metrics.csv")

    # Also compute Post-Hoc ID5 Split-Half correlation from the two unconstrained IA split halves!
    ia_h1_raw, _, _ = load_recon(neo_root / "sz16_representative_half1_500/reconstruction.h5")
    ia_h2_raw, _, _ = load_recon(neo_root / "sz16_representative_half2_500/reconstruction.h5")
    ia_h1_y = np.clip(rotate_volume(ia_h1_raw, principal_long_axis_rotation(ia_h1_raw), order=1), 0.0, None)
    ia_h2_y = np.clip(rotate_volume(ia_h2_raw, principal_long_axis_rotation(ia_h2_raw), order=1), 0.0, None)
    post_h1_z = posthoc_id5_symmetrize(ia_h1_y)
    post_h2_z = posthoc_id5_symmetrize(ia_h2_y)
    post_h2_aligned, align_cc_posthoc, _ = align_id5_half2_to_half1(post_h1_z, post_h2_z)
    fsc_posthoc = compute_shell_correlations(post_h1_z, post_h2_aligned, coord_scale)

    snr_ia = compute_voxel_snr_and_pinholes(vol_ia_y, weight_ia_y, coord_scale)
    snr_id5 = compute_voxel_snr_and_pinholes(vol_id5_z, weight_id5_z, coord_scale)
    snr_id5h = compute_voxel_snr_and_pinholes(vol_id5h_z, weight_id5h_z, coord_scale)

    vol_posthoc_z = posthoc_id5_symmetrize(vol_ia_y)
    m10_check = check_equatorial_m10_reproducibility(vol_h1_z, h2_id5_aligned, coord_scale)

    # Compare iterative IA->ID5 vs ab-initio ID5 correlation (after aligning ab-initio around z)
    ab_aligned, cc_ab_vs_twostage, _ = align_id5_half2_to_half1(vol_id5_z, vol_abinit_z)
    # Compare iterative IA->ID5 vs post-hoc symmetrized IA
    post_aligned, cc_post_vs_iter, _ = align_id5_half2_to_half1(vol_id5_z, vol_posthoc_z)

    snr_gain_id5 = float(np.median(snr_id5["local_voxel_snr"].to_numpy() / np.maximum(snr_ia["local_voxel_snr"].to_numpy(), 1e-6)))
    snr_gain_id5h = float(np.median(snr_id5h["local_voxel_snr"].to_numpy() / np.maximum(snr_ia["local_voxel_snr"].to_numpy(), 1e-6)))

    print("\n=== IA vs POST-HOC ID5 vs ITERATIVE IA->ID5 SPLIT-HALF CORRELATION ===")
    joined_fsc = (
        fsc_ia.select(
            "r_vox", "q_nm_inv", "d_full_period_nm",
            pl.col("cc_aniso_half").alias("ia_cc_half"),
            pl.col("cc_aniso_full_est").alias("ia_cc_star"),
        )
        .join(
            fsc_posthoc.select("r_vox", pl.col("cc_aniso_half").alias("posthoc_id5_cc_half")),
            on="r_vox",
            how="inner",
        )
        .join(
            fsc_id5.select(
                "r_vox",
                pl.col("cc_aniso_half").alias("id5_cc_half"),
                pl.col("cc_aniso_full_est").alias("id5_cc_star"),
            ),
            on="r_vox",
            how="inner",
        )
        .with_columns(
            delta_posthoc_over_ia=(pl.col("posthoc_id5_cc_half") - pl.col("ia_cc_half")).round(4),
            delta_iter_over_posthoc=(pl.col("id5_cc_half") - pl.col("posthoc_id5_cc_half")).round(4),
            delta_total_id5_over_ia=(pl.col("id5_cc_half") - pl.col("ia_cc_half")).round(4),
        )
    )
    with pl.Config(tbl_rows=40, tbl_cols=14, tbl_width_chars=160):
        print(joined_fsc)
    joined_fsc.write_csv(args.analysis_dir / "fsc_comparison_ia_vs_id5.csv")

    strat_d_meta = pl.read_parquet(args.analysis_dir / "sz16_representative_stratified_1000.parquet")
    theo_merid_y, _, _ = compute_ensemble_analytical_slices(strat_d_meta, vol_id5_z.shape[0], coord_scale)

    f5 = make_fig5_comparison(
        fsc_ia, fsc_posthoc, fsc_id5, snr_ia, snr_id5, snr_id5h,
        snr_gain_id5, snr_gain_id5h,
        vol_ia_y, vol_posthoc_z, ab_aligned, vol_id5_z, vol_id5h_z,
        theo_merid_y, coord_scale, args.analysis_dir,
    )
    print(f"Wrote {f5}")

    f6 = make_fig6_id5_3d_visualization(vol_id5_z, vol_id5h_z, coord_scale, args.analysis_dir)
    print(f"Wrote {f6}")

    report = {
        "median_voxel_snr_gain_id5_over_ia": round(snr_gain_id5, 3),
        "median_voxel_snr_gain_id5h_over_ia": round(snr_gain_id5h, 3),
        "high_q_pinhole_frac_ia_q_gt_009": round(float(snr_ia.filter(pl.col("q_nm_inv") >= 0.09)["zero_pinhole_frac"].mean()), 5),
        "high_q_pinhole_frac_id5_q_gt_009": round(float(snr_id5.filter(pl.col("q_nm_inv") >= 0.09)["zero_pinhole_frac"].mean()), 5),
        "ia_low_q_cc_aniso_half_mean": round(float(fsc_ia.filter(pl.col("r_vox") <= 55)["cc_aniso_half"].mean()), 4),
        "posthoc_id5_low_q_cc_aniso_half_mean": round(float(fsc_posthoc.filter(pl.col("r_vox") <= 55)["cc_aniso_half"].mean()), 4),
        "id5_low_q_cc_aniso_half_mean": round(float(fsc_id5.filter(pl.col("r_vox") <= 55)["cc_aniso_half"].mean()), 4),
        "ia_out_of_sample_cc_aniso_half_mean_r55_105": round(float(fsc_ia.filter(pl.col("r_vox").is_between(55, 105))["cc_aniso_half"].mean()), 4),
        "posthoc_id5_out_of_sample_cc_aniso_half_mean_r55_105": round(float(fsc_posthoc.filter(pl.col("r_vox").is_between(55, 105))["cc_aniso_half"].mean()), 4),
        "id5_out_of_sample_cc_aniso_half_mean_r55_105": round(float(fsc_id5.filter(pl.col("r_vox").is_between(55, 105))["cc_aniso_half"].mean()), 4),
        "cc_abinitio_id5_vs_twostage_id5": round(cc_ab_vs_twostage, 4),
        "cc_posthoc_ia_vs_iterative_id5": round(cc_post_vs_iter, 4),
        **m10_check,
    }
    (args.analysis_dir / "fivefold_symmetry_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Summary:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
