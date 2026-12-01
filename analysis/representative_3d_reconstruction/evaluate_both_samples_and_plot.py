"""Evaluate and visualize 3D Diffraction Intensity + Real-Space Object Reconstructions across
both Au Pentagonal Bipyramid samples (Au bipyramids 20-70 vs Au bipyramids 30-100) AND the larger
Au-Pd Core-Shell Nanorods sample (runs 301-395) in EuXFEL p010572.

Outputs:
1. outputs/fig14_both_bipyramid_samples_intensity_and_realspace.png
   - Matched-scale 3x4 comparison of Au bipyramids 20-70 (N=2,204, 483^3 True-D5h UD-PR-ID5) vs
     Au bipyramids 30-100 (N=3,158, 483^3 True-D5h UD-PR-ID5): meridional & equatorial 3D diffraction
     intensity slices, shell-normalized 10-fold facet anisotropy, matched-nm meridional & pentagonal
     equatorial real-space objects, 1D reciprocal/real-space overlays, and Gold-Standard Split-Half CC*.
2. outputs/fig15_aupd_coreshell_nanorod_intensity_and_realspace.png
   - Matched-scale 2x4 presentation of Au-Pd core-shell nanorods (N=3,052, 483^3) alongside
     Au bipyramids 30-100 & 20-70: 3D diffraction intensity slices, shell-normalized equatorial
     anisotropy, 3D real-space core-shell object slices, radial/axial core-shell density profiles,
     and Gold-Standard Split-Half validation (IA vs ID4H).
3. Clean shareable packages:
   - share_bipyramid_20_70_id5_3d_recon/
   - share_aupd_nanorod_3d_recon/
   - outputs/multi_sample_3d_comparison_summary.json & multi_sample_split_half_fsc.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import polars as pl
from scipy.ndimage import affine_transform, map_coordinates
from scipy.spatial.transform import Rotation

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from evaluate_d5h_pentagon_recon import (
    compute_shell_normalized_equatorial,
    measure_equatorial_pentagon_contour,
)
from evaluate_highres_and_update_package import compute_coherent_meridional_correlations
from evaluate_pr_assist import compute_3d_voxel_split_half_cc, load_pr_recon
from evaluate_uniform_density_and_update_package import (
    align_real_space_d5,
    compute_real_space_uniformity_stats,
)
from evaluate_wideq_and_update_package import (
    EWALD_RAD_BIN4_PX,
    WAVELENGTH_NM,
    align_id5_fast,
    find_threshold_crossing,
)
from spb_pipeline.config import DEFAULT_CONFIG, load_config


def align_around_z_general(
    v1: np.ndarray,
    v2: np.ndarray,
    max_deg: float = 90.0,
    n_steps: int = 90,
) -> tuple[np.ndarray, float, float, bool]:
    """Align v2 to v1 via rotation around z-axis and optional z -> -z flip on an inner coherent shell."""
    n = v1.shape[0]
    c = n // 2
    hw = min(56, c - 2)
    s = slice(c - hw, c + hw + 1)
    b1 = v1[s, s, s].astype(np.float64)
    b2_0 = v2[s, s, s].astype(np.float64)
    ax = np.arange(b1.shape[0], dtype=np.float64) - float(hw)
    rr = np.sqrt(ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2)
    shell = (rr >= 16.0) & (rr <= float(hw - 2))
    ref = b1[shell] - b1[shell].mean()
    n_ref = float(np.linalg.norm(ref)) + 1e-12
    cb = np.full(3, float(hw), dtype=np.float64)

    best_cc = -1.0
    best_deg = 0.0
    best_flip = False
    for flip_z in (False, True):
        src = b2_0[:, :, ::-1] if flip_z else b2_0
        for deg in np.linspace(0.0, max_deg, n_steps, endpoint=False):
            rm = Rotation.from_euler("z", float(deg), degrees=True).as_matrix()
            rot = affine_transform(src, rm, offset=cb - rm @ cb, order=1, mode="constant", cval=0.0)
            cur = rot[shell] - rot[shell].mean()
            cc = float(np.dot(ref, cur) / (n_ref * (float(np.linalg.norm(cur)) + 1e-12)))
            if cc > best_cc:
                best_cc = cc
                best_deg = float(deg)
                best_flip = flip_z

    full_src = v2[:, :, ::-1] if best_flip else v2
    if abs(best_deg) > 1e-6:
        cf = np.full(3, 0.5 * (n - 1.0), dtype=np.float64)
        rm_f = Rotation.from_euler("z", best_deg, degrees=True).as_matrix()
        v2_al = affine_transform(full_src, rm_f, offset=cf - rm_f @ cf, order=1, mode="constant", cval=0.0).astype(np.float32)
    else:
        v2_al = full_src.astype(np.float32)
    return v2_al, best_cc, best_deg, best_flip


def canonicalize_ia_volume_pair(
    v_raw: np.ndarray,
    v_clean: np.ndarray,
    rho: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rotate an unconstrained IA reconstruction so its real-space long axis lies on axis 2 and widest axis on axis 0."""
    n = rho.shape[0]
    c = 0.5 * (n - 1.0)
    pos = np.maximum(rho, 0.0)
    nz = pos[pos > 0]
    thr = float(np.percentile(nz, 45.0)) if len(nz) >= 20 else 0.0
    m = pos > thr
    i0, i1, i2 = np.indices(rho.shape, dtype=np.float64) - c
    pts = np.column_stack([i0[m], i1[m], i2[m]])
    wt = pos[m].astype(np.float64)
    cov = (pts * wt[:, None]).T @ pts / (wt.sum() + 1e-12)
    _, evecs = np.linalg.eigh(cov)
    u_long = evecs[:, 2]
    if u_long[2] < 0:
        u_long = -u_long
    e1 = evecs[:, 1]
    e2 = np.cross(u_long, e1)
    e2 /= np.linalg.norm(e2) + 1e-12
    e1 = np.cross(e2, u_long)
    rm = np.column_stack([e1, e2, u_long])
    if np.linalg.det(rm) < 0:
        rm[:, 1] = -rm[:, 1]
    off = np.full(3, c) - rm @ np.full(3, c)
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import affine_transform as cu_aff
        rm_cp = cp.asarray(rm, dtype=cp.float32)
        off_cp = cp.asarray(off, dtype=cp.float32)
        out = []
        for arr in (v_raw, v_clean, rho, w):
            g = cp.asarray(arr, dtype=cp.float32)
            r = cu_aff(g, rm_cp, offset=off_cp, order=1, mode="constant", cval=0.0).get().astype(np.float32)
            del g
            cp.get_default_memory_pool().free_all_blocks()
            out.append(r)
        return tuple(out)
    except Exception:
        return (
            affine_transform(v_raw, rm, offset=off, order=1, mode="constant", cval=0.0).astype(np.float32),
            affine_transform(v_clean, rm, offset=off, order=1, mode="constant", cval=0.0).astype(np.float32),
            affine_transform(rho, rm, offset=off, order=1, mode="constant", cval=0.0).astype(np.float32),
            affine_transform(w, rm, offset=off, order=1, mode="constant", cval=0.0).astype(np.float32),
        )


def measure_real_space_extent_0p5(rho: np.ndarray, dx_nm: float, ref_pct: float = 75.0) -> dict:
    """Measure full 0.5-contour physical dimensions (L_z, W_x, W_y) and equatorial contour harmonics."""
    n = rho.shape[0]
    c = (n - 1) / 2.0
    ic = n // 2
    pos = rho[rho > 0.20 * rho.max()]
    rho_ref = float(np.percentile(pos, ref_pct)) if len(pos) >= 20 else max(float(rho.max()), 1e-12)
    norm_3d = rho.astype(np.float64) / (rho_ref + 1e-12)

    # Axial 0.5-contour full length along z (averaged over central r_perp <= 2 voxels)
    ax = np.arange(n, dtype=np.float64) - c
    rp2 = np.hypot(ax[:, None], ax[None, :])
    z_prof = norm_3d[rp2 <= 2.2, :].mean(axis=0)
    zg = np.linspace(1.0, min(60.0, c - 2.0), 600)
    zp = map_coordinates(z_prof, [c + zg], order=1)
    zm = map_coordinates(z_prof, [c - zg], order=1)
    ip = np.where(zp >= 0.5)[0]
    im = np.where(zm >= 0.5)[0]
    z_half_p = float(zg[ip[-1]] * dx_nm) if len(ip) else 0.0
    z_half_m = float(zg[im[-1]] * dx_nm) if len(im) else 0.0
    L_05 = z_half_p + z_half_m

    # Equatorial 0.5-contour radius R(phi) at z = 0
    eq_norm = norm_3d[:, :, ic]
    th = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    rg = np.linspace(1.5, min(32.0, c - 2.0), 620)
    rc = np.zeros_like(th)
    for i, t in enumerate(th):
        pr = map_coordinates(eq_norm, np.vstack([c + rg * np.cos(t), c + rg * np.sin(t)]), order=1)
        idx = np.where(pr >= 0.5)[0]
        rc[i] = rg[idx[-1]] * dx_nm if len(idx) else 0.0

    r_mean = float(np.mean(rc)) + 1e-12
    m4_pct = round(float(200.0 * np.abs(np.mean(rc * np.exp(-1j * 4 * th))) / r_mean), 2)
    m5_pct = round(float(200.0 * np.abs(np.mean(rc * np.exp(-1j * 5 * th))) / r_mean), 2)
    supp_vol = float(np.count_nonzero(norm_3d >= 0.5) * (dx_nm ** 3))
    return {
        "rho_ref": rho_ref,
        "length_0p5_nm": round(L_05, 2),
        "eq_mean_diam_0p5_nm": round(2.0 * float(np.mean(rc)), 2),
        "eq_min_width_0p5_nm": round(2.0 * float(rc.min()), 2),
        "eq_max_diam_0p5_nm": round(2.0 * float(rc.max()), 2),
        "apothem_vertex_ratio": round(float(rc.min() / max(rc.max(), 1e-9)), 3),
        "m4_contour_pct": m4_pct,
        "m5_contour_pct": m5_pct,
        "volume_0p5_nm3": round(supp_vol, 0),
        "rc_nm": rc,
        "eq_norm": eq_norm,
        "z_prof_norm": z_prof,
    }


def export_share_package(
    share_dir: Path,
    h5_filename: str,
    sample_desc: str,
    point_group_desc: str,
    src_h5: Path,
    meta_pq: Path,
    vol_raw: np.ndarray,
    vol_clean: np.ndarray,
    rho: np.ndarray,
    weight: np.ndarray,
    coord_scale: float,
    dx_nm: float,
    vox_cc: pl.DataFrame,
    rz_cc: pl.DataFrame,
    overview_png: Path,
) -> None:
    share_dir.mkdir(parents=True, exist_ok=True)
    slices_dir = share_dir / "slices_2d"
    slices_dir.mkdir(parents=True, exist_ok=True)

    n = vol_clean.shape[0]
    c = n // 2
    vox_idx = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    q_1_over_d = ((vox_idx / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)).astype(np.float32)
    q_2pi_over_d = (2.0 * np.pi * q_1_over_d).astype(np.float32)
    x_real_nm = (vox_idx * dx_nm).astype(np.float32)

    with h5py.File(src_h5, "r") as src:
        frame_ids = src["frame_id"][:]
        fl_init = src["fluence_initial"][:]
        fl_final = src["fluence_final"][:]
        src_attrs = dict(src.attrs.items())

    r_min_vox = float(src_attrs.get("minimum_detector_radius", 31.0)) * coord_scale
    ax_f = np.arange(n, dtype=np.float32) - np.float32(0.5 * (n - 1.0))
    rr_3d = np.sqrt(ax_f[:, None, None] ** 2 + ax_f[None, :, None] ** 2 + ax_f[None, None, :] ** 2)
    vol_meas_only = np.where(rr_3d >= r_min_vox, vol_clean, 0.0).astype(np.float32)
    supp_u8 = (rho > (0.02 * max(float(rho.max()), 1e-12))).astype(np.uint8)

    dst_h5 = share_dir / h5_filename
    tmp_h5 = share_dir / f".tmp_{h5_filename}"
    with h5py.File(tmp_h5, "w") as fh:
        fh.create_dataset("intensity_pr_clean", data=vol_clean.astype("f4"), shuffle=True, compression="gzip", compression_opts=3)
        fh.create_dataset("intensity_bg_subtracted", data=vol_meas_only, shuffle=True, compression="gzip", compression_opts=3)
        fh.create_dataset("intensity", data=vol_raw.astype("f4"), shuffle=True, compression="gzip", compression_opts=3)
        fh.create_dataset("real_space_density", data=rho.astype("f4"), shuffle=True, compression="gzip", compression_opts=3)
        fh.create_dataset("real_space_support", data=supp_u8, shuffle=True, compression="gzip", compression_opts=3)
        fh.create_dataset("weight", data=weight.astype("f4"), shuffle=True, compression="gzip", compression_opts=3)
        fh.create_dataset("frame_id", data=frame_ids)
        fh.create_dataset("fluence_initial", data=fl_init.astype("f4"))
        fh.create_dataset("fluence_final", data=fl_final.astype("f4"))
        fh.create_dataset("q_1_over_d_nm_inv", data=q_1_over_d)
        fh.create_dataset("q_2pi_over_d_nm_inv", data=q_2pi_over_d)
        fh.create_dataset("x_real_space_nm", data=x_real_nm)
        for k, v in src_attrs.items():
            fh.attrs[k] = v
        fh.attrs["sample"] = sample_desc
        fh.attrs["real_space_point_group"] = point_group_desc
        fh.attrs["real_space_voxel_nm"] = float(dx_nm)
    tmp_h5.replace(dst_h5)

    meta_df = pl.read_parquet(meta_pq)
    meta_df.write_parquet(share_dir / f"selected_{meta_df.height}_frames.parquet", compression="zstd")
    meta_df.write_csv(share_dir / f"selected_{meta_df.height}_frames.csv")

    joined_val = vox_cc.join(
        rz_cc.select("r_vox", pl.col("id5_cc_half").alias("meridional_cc_half"), pl.col("id5_cc_star").alias("meridional_cc_star")),
        on="r_vox",
        how="left",
    )
    joined_val.write_csv(share_dir / "split_half_fsc_validation.csv")
    np.savez_compressed(
        slices_dir / "slices_2d_float32.npz",
        q_1_over_d_nm_inv=q_1_over_d,
        x_real_space_nm=x_real_nm,
        meridional_qx_qz=vol_clean[:, c, :].T.astype(np.float32),
        meridional_qy_qz=vol_clean[c, :, :].T.astype(np.float32),
        equatorial_qx_qy=vol_clean[:, :, c].T.astype(np.float32),
        real_space_meridional_xz=rho[:, c, :].T.astype(np.float32),
        real_space_equatorial_xy=rho[:, :, c].T.astype(np.float32),
    )
    if overview_png.is_file():
        (share_dir / "2d_slices_overview.png").write_bytes(overview_png.read_bytes())


def render_fig14_both_bipyramids(
    bp20: dict,
    bp30: dict,
    out_png: Path,
) -> None:
    """Render matched-scale 3x4 comparison of Au bipyramids 20-70 vs Au bipyramids 30-100."""
    n = bp30["vol_clean"].shape[0]
    c = n // 2
    cs = bp30["cs"]
    dx = bp30["dx_nm"]
    vox_idx = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    q_axis = ((vox_idx / cs) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)).astype(np.float32)
    q_max = float(q_axis[-1])
    d_min = 1.0 / q_max
    lim = round(q_max * 0.996, 4)
    ext_q = [float(q_axis[0]), float(q_axis[-1]), float(q_axis[0]), float(q_axis[-1])]
    q_bstop = float(31.0 / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM))
    th_ring = np.linspace(0.0, 2.0 * np.pi, 240)
    th_p = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)

    # Identical physical nm windows for BOTH bipyramid samples!
    hw_xm = int(round(23.0 / dx))
    hw_zm = int(round(41.0 / dx))
    ext_xz = [-hw_xm * dx, hw_xm * dx, -hw_zm * dx, hw_zm * dx]
    hw_xy = int(round(18.5 / dx))
    ext_xy = [-hw_xy * dx, hw_xy * dx, -hw_xy * dx, hw_xy * dx]

    fig = plt.figure(figsize=(21.5, 16.0), constrained_layout=True)
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.02, 1.02, 0.96])

    for row_i, (tag_row, d) in enumerate([
        ("A", bp20),
        ("B", bp30),
    ]):
        vol = d["vol_clean"]
        rho = d["rho"]
        ext_info = d["ext"]
        stats_u = d["u_stats"]
        r_min_vox = 31.0 * cs
        r_max_vox = min(480.0 * cs, 0.5 * (n - 1.0) - 0.5)
        ax_f = np.arange(n, dtype=np.float32) - np.float32(0.5 * (n - 1.0))
        rr_3d = np.sqrt(ax_f[:, None, None] ** 2 + ax_f[None, :, None] ** 2 + ax_f[None, None, :] ** 2)
        meas = vol[(rr_3d >= r_min_vox) & (vol > 1e-5)] ** 0.18
        vmax = float(np.percentile(meas, 99.88))
        vmin = float(np.percentile(meas, 2.0))

        merid = vol[:, c, :].T
        equat = vol[:, :, c].T
        eq_aniso = compute_shell_normalized_equatorial(vol, r_min_vox, r_max_vox)
        alpha_deg = np.degrees(np.arctan2(ext_info["eq_max_diam_0p5_nm"], max(ext_info["length_0p5_nm"], 1.0)))
        alpha_rad = np.radians(alpha_deg)
        qq = np.linspace(0.022, lim * 0.92, 90)

        # Col 0: Meridional 3D Diffraction Intensity
        ax0 = fig.add_subplot(gs[row_i, 0])
        im0 = ax0.imshow(np.clip(merid, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext_q)
        ax0.plot(q_bstop * np.cos(th_ring), q_bstop * np.sin(th_ring), ":", color="#ffffff", lw=0.9, alpha=0.82)
        for sx in (-1, 1):
            for sy in (-1, 1):
                ax0.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=1.0, alpha=0.75)
        ax0.text(-0.95 * lim, 0.88 * lim, f"Facet normal (±{alpha_deg:.1f}°)", color="#4cc9f0", fontsize=8.3, fontweight="bold")
        ax0.set_xlim(-lim, lim); ax0.set_ylim(-lim, lim)
        ax0.set_xlabel("q_x (nm⁻¹)", fontsize=9.5); ax0.set_ylabel("q_∥ along 5-fold axis (nm⁻¹)", fontsize=9.5)
        ax0.set_title(
            f"{tag_row}1. {d['title_short']} — Meridional I(q_x, 0, q_∥)\n(N={d['n_frames']:,}, 483³, d_min = {d_min:.2f} nm)",
            fontsize=9.8, fontweight="bold",
        )
        fig.colorbar(im0, ax=ax0, shrink=0.82, pad=0.02, label="I(q)^0.18")

        # Col 1: Equatorial 3D Diffraction Intensity + Shell-Normalized 10-Fold Inset
        ax1 = fig.add_subplot(gs[row_i, 1])
        im1 = ax1.imshow(np.clip(equat, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext_q)
        ax1.plot(q_bstop * np.cos(th_ring), q_bstop * np.sin(th_ring), ":", color="#ffffff", lw=0.9, alpha=0.82)
        ax1.set_xlim(-lim, lim); ax1.set_ylim(-lim, lim)
        ax1.set_xlabel("q_x (nm⁻¹)", fontsize=9.5); ax1.set_ylabel("q_y (nm⁻¹)", fontsize=9.5)
        ax1.set_title(
            f"{tag_row}2. {d['title_short']} — Equatorial I(q_x, q_y, 0)\n(Inset: I / ⟨I⟩_φ 10-Fold Facet Petals)",
            fontsize=9.8, fontweight="bold",
        )
        fig.colorbar(im1, ax=ax1, shrink=0.82, pad=0.02, label="I(q)^0.18")
        ins = ax1.inset_axes([0.60, 0.60, 0.37, 0.37])
        ins.imshow(eq_aniso.T, origin="lower", cmap="RdBu_r", vmin=0.60, vmax=1.40, extent=ext_q)
        ins.set_xlim(-0.24, 0.24); ins.set_ylim(-0.24, 0.24)
        ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor("#ffffff"); sp.set_linewidth(0.85)
        ins.set_title("I / ⟨I⟩_φ", color="white", fontsize=7.3, fontweight="bold", pad=2.0)

        # Col 2: Real-Space Meridional Slice rho(x, 0, z) on IDENTICAL nm window!
        ax2 = fig.add_subplot(gs[row_i, 2])
        rho_m = rho[c - hw_xm : c + hw_xm + 1, c, c - hw_zm : c + hw_zm + 1].T / (stats_u["core_median_rho"] + 1e-12)
        im2 = ax2.imshow(rho_m, origin="lower", cmap="magma", vmin=0.0, vmax=1.22, extent=ext_xz)
        ax2.set_xlabel("x (nm)", fontsize=9.5); ax2.set_ylabel("z along 5-fold axis (nm)", fontsize=9.5)
        cv_pct = 100.0 * stats_u["cv_interior_core"]
        ax2.set_title(
            f"{tag_row}3. Real-Space Meridional ρ(x, 0, z)\nL_0.5 = {ext_info['length_0p5_nm']:.1f} nm, CV_core = {cv_pct:.2f}%",
            fontsize=9.8, fontweight="bold",
        )
        fig.colorbar(im2, ax=ax2, shrink=0.82, pad=0.02, label="ρ / ρ_bulk")

        # Col 3: Real-Space Equatorial Slice rho(x, y, 0) on IDENTICAL nm window!
        ax3 = fig.add_subplot(gs[row_i, 3])
        eq_crop = ext_info["eq_norm"][c - hw_xy : c + hw_xy + 1, c - hw_xy : c + hw_xy + 1].T
        im3 = ax3.imshow(eq_crop, origin="lower", cmap="magma", vmin=0.0, vmax=1.22, extent=ext_xy)
        rc = ext_info["rc_nm"]
        ax3.plot(rc * np.cos(th_p), rc * np.sin(th_p), "-", color="#4cc9f0", lw=2.2, label="0.5·ρ_bulk contour")
        ax3.set_xlabel("x (nm)", fontsize=9.5); ax3.set_ylabel("y (nm)", fontsize=9.5)
        ax3.set_title(
            f"{tag_row}4. Real-Space Equatorial ρ(x, y, 0)\nD_vertex = {ext_info['eq_max_diam_0p5_nm']:.1f} nm, m=5 = {ext_info['m5_contour_pct']:.1f}%",
            fontsize=9.8, fontweight="bold",
        )
        fig.colorbar(im3, ax=ax3, shrink=0.82, pad=0.02, label="ρ / ρ_bulk")

    # Row 2, Col 0 (C1): Overlaid 1D Reciprocal-Space Equatorial & Longitudinal Profiles
    ax_c1 = fig.add_subplot(gs[2, 0])
    ax_f = np.arange(n, dtype=np.float32) - np.float32(0.5 * (n - 1.0))
    rp_int = np.rint(np.hypot(ax_f[:, None], ax_f[None, :])).astype(np.int32)
    r_all = np.arange(0, c - 3)
    q_all = q_axis[c + r_all]
    par_m = rp_int <= 2
    for d, col_eq, col_par, lbl in [
        (bp20, "#2b8cbe", "#41b6c4", "Au 20-70"),
        (bp30, "#d95f02", "#e7298a", "Au 30-100"),
    ]:
        v = d["vol_clean"]
        eq_s = v[:, :, c - 1 : c + 2].mean(axis=2)
        eq_1d = np.array([float(eq_s[rp_int == r0].mean()) if np.any(rp_int == r0) else float(eq_s[c, c]) for r0 in r_all])
        par_1d = np.array([0.5 * float(v[par_m, c + r0].mean() + v[par_m, c - r0].mean()) for r0 in r_all])
        # Normalize I(0)=100 so Bessel zero shifts are directly comparable
        s0 = 100.0 / max(float(eq_1d[0]), 1e-6)
        ax_c1.semilogy(q_all, np.maximum(eq_1d * s0, 1e-5), "-", lw=2.1, color=col_eq, label=f"{lbl} Equatorial I(q_⊥, 0)")
        ax_c1.semilogy(q_all, np.maximum(par_1d * s0, 1e-5), "--", lw=1.7, color=col_par, label=f"{lbl} Longitudinal I(0, q_∥)")
    ax_c1.axvspan(0.0, q_bstop, color="#4cc9f0", alpha=0.13)
    ax_c1.set_xlim(0.0, q_max); ax_c1.set_ylim(2e-5, 220.0)
    ax_c1.set_xlabel("q = 1/d (nm⁻¹)", fontsize=9.5); ax_c1.set_ylabel("Normalized Coherent I(q) (I(0)=100)", fontsize=9.5)
    ax_c1.set_title("C1. 1D Diffraction Comparison\nInward Shift of Bessel Rings on Larger 30-100", fontsize=9.8, fontweight="bold")
    ax_c1.legend(fontsize=7.3, loc="upper right"); ax_c1.grid(alpha=0.25, which="both")

    # Row 2, Col 1 (C2): Overlaid 1D Real-Space Flat-Top Axial & Equatorial Density Profiles
    ax_c2 = fig.add_subplot(gs[2, 1])
    z_nm = vox_idx * dx
    for d, col, lbl in [(bp20, "#2b8cbe", "Au 20-70"), (bp30, "#d95f02", "Au 30-100")]:
        rho_n = d["rho"] / (d["u_stats"]["core_median_rho"] + 1e-12)
        ax_c2.plot(z_nm, rho_n[c, c, :], "-", lw=2.3, color=col, label=f"{lbl} Axial ρ(0,0,z) (L={d['ext']['length_0p5_nm']:.1f} nm)")
        ax_c2.plot(z_nm, rho_n[:, c, c], "--", lw=1.9, color=col, alpha=0.85, label=f"{lbl} Waist ρ(x,0,0) (D={d['ext']['eq_max_diam_0p5_nm']:.1f} nm)")
    ax_c2.axhline(1.0, color="#444444", ls=":", lw=1.0)
    ax_c2.axhline(0.5, color="#888888", ls=":", lw=0.9)
    ax_c2.set_xlim(-42.0, 42.0); ax_c2.set_ylim(-0.05, 1.18)
    ax_c2.set_xlabel("Real-space coordinate z or x (nm)", fontsize=9.5)
    ax_c2.set_ylabel("Normalized Electron Density ρ / ρ_bulk", fontsize=9.5)
    ax_c2.set_title("C2. 1D Real-Space Uniformity & Size Step\nFlat-Top Bulk Au Interior (CV_core < 0.8%)", fontsize=9.8, fontweight="bold")
    ax_c2.legend(fontsize=7.3, loc="upper right"); ax_c2.grid(alpha=0.25)

    # Row 2, Col 2 (C3): Overlaid Equatorial Pentagonal Contours (Full + Split-Half Reproducibility)
    ax_c3 = fig.add_subplot(gs[2, 2])
    for d, col, lbl in [(bp20, "#2b8cbe", "Au bipyramids 20-70"), (bp30, "#d95f02", "Au bipyramids 30-100")]:
        rc = d["ext"]["rc_nm"]
        rc1 = d["ext_h1"]["rc_nm"]
        rc2 = d["ext_h2"]["rc_nm"]
        th_c = np.append(th_p, th_p[0])
        for r_arr, lw, ls, al, lb in [
            (rc, 2.4, "-", 1.0, f"{lbl} ({d['ext']['eq_max_diam_0p5_nm']:.1f} nm, m5={d['ext']['m5_contour_pct']:.1f}%)"),
            (rc1, 1.1, "--", 0.55, None),
            (rc2, 1.1, ":", 0.55, None),
        ]:
            rr_c = np.append(r_arr, r_arr[0])
            ax_c3.plot(rr_c * np.cos(th_c), rr_c * np.sin(th_c), ls=ls, lw=lw, color=col, alpha=al, label=lb)
    ax_c3.set_aspect("equal")
    ax_c3.set_xlim(-16.0, 16.0); ax_c3.set_ylim(-16.0, 16.0)
    ax_c3.set_xlabel("x (nm)", fontsize=9.5); ax_c3.set_ylabel("y (nm)", fontsize=9.5)
    ax_c3.set_title("C3. Equatorial Pentagonal Contours (z = 0)\nSolid: Full Dataset | Dashed/Dotted: Split Halves", fontsize=9.8, fontweight="bold")
    ax_c3.legend(fontsize=7.5, loc="lower left"); ax_c3.grid(alpha=0.25)

    # Row 2, Col 3 (C4): Gold-Standard Split-Half Validation Curves for Both Bipyramid Samples
    ax_c4 = fig.add_subplot(gs[2, 3])
    for d, col, lbl in [(bp20, "#2b8cbe", "Au 20-70"), (bp30, "#d95f02", "Au 30-100")]:
        qv = d["vox_cc"]["q_nm_inv"].to_numpy()
        ax_c4.plot(qv, d["vox_cc"]["voxel_cc_star"].to_numpy(), "o-", ms=3.5, lw=2.2, color=col,
                   label=f"{lbl} 3D Voxel CC* (0.50 @ {d['d_vox_ccstar50']:.2f} nm)")
        ax_c4.plot(qv, d["rz_cc"]["id5_cc_star"].to_numpy(), "--", lw=1.7, color=col, alpha=0.80,
                   label=f"{lbl} Meridional CC* (0.50 @ {d['d_merid_ccstar50']:.2f} nm)")
    ax_c4.axhline(0.50, color="#333333", ls=":", lw=1.0, label="CC* = 0.50 cutoff")
    ax_c4.axhline(0.143, color="#888888", ls=":", lw=0.9)
    ax_c4.set_xlim(0.015, q_max * 1.02); ax_c4.set_ylim(-0.04, 1.05)
    ax_c4.set_xlabel("q = 1/d (nm⁻¹)", fontsize=9.5); ax_c4.set_ylabel("Gold-Standard Split-Half CC*", fontsize=9.5)
    ax_c4.set_title("C4. Independent Split-Half 3D Resolution\nSub-4.2 nm 3D Voxel Reproducibility on Both Samples", fontsize=9.8, fontweight="bold")
    ax_c4.legend(fontsize=7.2, loc="lower left"); ax_c4.grid(alpha=0.25)

    fig.suptitle(
        f"Matched-Scale 3D Diffraction Intensity & Real-Space Uniform-Density Reconstructions of Both Au Bipyramid Samples (20-70 vs 30-100, {n}³, d_min = {d_min:.2f} nm)",
        fontsize=13.0, fontweight="bold",
    )
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def render_fig15_aupd_and_comparison(
    aupd_best: dict,
    aupd_alt: dict,
    bp30: dict,
    bp20: dict,
    out_png: Path,
) -> None:
    """Render 2x4 3D Diffraction Intensity & Real-Space Object presentation for Au-Pd Core-Shell Nanorods + Size Comparison."""
    n = aupd_best["vol_clean"].shape[0]
    c = n // 2
    cs = aupd_best["cs"]
    dx = aupd_best["dx_nm"]
    vox_idx = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    q_axis = ((vox_idx / cs) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)).astype(np.float32)
    q_max = float(q_axis[-1])
    d_min = 1.0 / q_max
    lim = round(q_max * 0.996, 4)
    ext_q = [float(q_axis[0]), float(q_axis[-1]), float(q_axis[0]), float(q_axis[-1])]
    q_bstop = float(31.0 / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM))
    th_ring = np.linspace(0.0, 2.0 * np.pi, 240)
    th_p = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)

    vol = aupd_best["vol_clean"]
    rho = aupd_best["rho"]
    ext_info = aupd_best["ext"]
    r_min_vox = 31.0 * cs
    r_max_vox = min(480.0 * cs, 0.5 * (n - 1.0) - 0.5)
    ax_f = np.arange(n, dtype=np.float32) - np.float32(0.5 * (n - 1.0))
    rr_3d = np.sqrt(ax_f[:, None, None] ** 2 + ax_f[None, :, None] ** 2 + ax_f[None, None, :] ** 2)
    meas = vol[(rr_3d >= r_min_vox) & (vol > 1e-5)] ** 0.18
    vmax = float(np.percentile(meas, 99.88))
    vmin = float(np.percentile(meas, 2.0))

    merid = vol[:, c, :].T
    equat = vol[:, :, c].T
    eq_aniso = compute_shell_normalized_equatorial(vol, r_min_vox, r_max_vox)

    fig = plt.figure(figsize=(21.5, 11.2), constrained_layout=True)
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.02, 1.0])

    # A1: Au-Pd Meridional 3D Diffraction Intensity
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(np.clip(merid, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext_q)
    ax0.plot(q_bstop * np.cos(th_ring), q_bstop * np.sin(th_ring), ":", color="#ffffff", lw=0.9, alpha=0.82)
    ax0.set_xlim(-lim, lim); ax0.set_ylim(-lim, lim)
    ax0.set_xlabel("q_x (nm⁻¹)", fontsize=9.5); ax0.set_ylabel("q_∥ along rod axis (nm⁻¹)", fontsize=9.5)
    ax0.set_title(
        f"A1. Au-Pd Core-Shell Nanorods — Meridional I(q_x, 0, q_∥)\n(N={aupd_best['n_frames']:,}, {aupd_best['sym_label']}, d_min = {d_min:.2f} nm)",
        fontsize=9.8, fontweight="bold",
    )
    fig.colorbar(im0, ax=ax0, shrink=0.82, pad=0.02, label="I(q)^0.18")

    # A2: Au-Pd Equatorial 3D Diffraction Intensity
    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(np.clip(equat, 0, None) ** 0.18, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext_q)
    ax1.plot(q_bstop * np.cos(th_ring), q_bstop * np.sin(th_ring), ":", color="#ffffff", lw=0.9, alpha=0.82)
    ax1.set_xlim(-lim, lim); ax1.set_ylim(-lim, lim)
    ax1.set_xlabel("q_x (nm⁻¹)", fontsize=9.5); ax1.set_ylabel("q_y (nm⁻¹)", fontsize=9.5)
    ax1.set_title(
        "A2. Au-Pd Core-Shell Nanorods — Equatorial I(q_x, q_y, 0)\nOrthogonal Cuboid Facet Streaks & Fine Subsidiary Rings",
        fontsize=9.8, fontweight="bold",
    )
    fig.colorbar(im1, ax=ax1, shrink=0.82, pad=0.02, label="I(q)^0.18")

    # A3: Shell-Normalized Equatorial Anisotropy I(qx, qy, 0) / <I>_phi
    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(eq_aniso.T, origin="lower", cmap="RdBu_r", vmin=0.55, vmax=1.45, extent=ext_q)
    ax2.set_xlim(-0.26, 0.26); ax2.set_ylim(-0.26, 0.26)
    ax2.set_xlabel("q_x (nm⁻¹)", fontsize=9.5); ax2.set_ylabel("q_y (nm⁻¹)", fontsize=9.5)
    ax2.set_title(
        "A3. Shell-Normalized Equatorial I(q_⊥, φ, 0) / ⟨I⟩_φ\n4-Fold Cuboid Facet Arms (Contrast vs 10-Fold Bipyramid)",
        fontsize=9.8, fontweight="bold",
    )
    fig.colorbar(im2, ax=ax2, shrink=0.82, pad=0.02, label="I / ⟨I⟩_φ")

    # A4: Gold-Standard Split-Half Validation (Au-Pd ID4H & IA + Au Bipyramids Reference)
    ax3 = fig.add_subplot(gs[0, 3])
    qv = aupd_best["vox_cc"]["q_nm_inv"].to_numpy()
    ax3.plot(qv, aupd_best["vox_cc"]["voxel_cc_star"].to_numpy(), "o-", ms=3.5, lw=2.3, color="#1b9e77",
             label=f"Au-Pd {aupd_best['sym_label']} Voxel CC* (0.50 @ {aupd_best['d_vox_ccstar50']:.2f} nm)")
    ax3.plot(qv, aupd_best["rz_cc"]["id5_cc_star"].to_numpy(), "-.", lw=1.8, color="#66a61e",
             label=f"Au-Pd {aupd_best['sym_label']} Meridional CC* (0.50 @ {aupd_best['d_merid_ccstar50']:.2f} nm)")
    ax3.plot(qv, aupd_alt["vox_cc"]["voxel_cc_star"].to_numpy(), "--", lw=1.6, color="#7570b3",
             label=f"Au-Pd {aupd_alt['sym_label']} Voxel CC* (0.50 @ {aupd_alt['d_vox_ccstar50']:.2f} nm)")
    ax3.axhline(0.50, color="#333333", ls=":", lw=1.0)
    ax3.axhline(0.143, color="#888888", ls=":", lw=0.9)
    ax3.set_xlim(0.015, q_max * 1.02); ax3.set_ylim(-0.04, 1.05)
    ax3.set_xlabel("q = 1/d (nm⁻¹)", fontsize=9.5); ax3.set_ylabel("Gold-Standard Split-Half CC*", fontsize=9.5)
    ax3.set_title("A4. Independent Split-Half 3D Reproducibility\n(N = 1,526 vs 1,526 Unpumped Au-Pd Monomers)", fontsize=9.8, fontweight="bold")
    ax3.legend(fontsize=7.3, loc="lower left"); ax3.grid(alpha=0.25)

    # Row 1: Matched-Scale Real-Space Comparison (Au-Pd vs Au 30-100) + Core-Shell Profiles
    max_half_z = max(48.0, 0.68 * ext_info["length_0p5_nm"])
    max_half_x = max(28.0, 0.72 * ext_info["eq_max_diam_0p5_nm"])
    hw_xm = int(round(max_half_x / dx))
    hw_zm = int(round(max_half_z / dx))
    ext_xz = [-hw_xm * dx, hw_xm * dx, -hw_zm * dx, hw_zm * dx]
    hw_xy = int(round(max_half_x / dx))
    ext_xy = [-hw_xy * dx, hw_xy * dx, -hw_xy * dx, hw_xy * dx]

    rho_ref = ext_info["rho_ref"]
    # B1: Au-Pd Real-Space Meridional Slice
    ax_b0 = fig.add_subplot(gs[1, 0])
    im_b0 = ax_b0.imshow(
        rho[c - hw_xm : c + hw_xm + 1, c, c - hw_zm : c + hw_zm + 1].T / (rho_ref + 1e-12),
        origin="lower", cmap="magma", vmin=0.0, vmax=1.18, extent=ext_xz,
    )
    ax_b0.set_xlabel("x (nm)", fontsize=9.5); ax_b0.set_ylabel("z along rod axis (nm)", fontsize=9.5)
    ax_b0.set_title(
        f"B1. Au-Pd Real-Space Meridional ρ(x, 0, z)\nW_0.5 = {ext_info['eq_mean_diam_0p5_nm']:.1f} nm × L_0.5 = {ext_info['length_0p5_nm']:.1f} nm",
        fontsize=9.8, fontweight="bold",
    )
    fig.colorbar(im_b0, ax=ax_b0, shrink=0.82, pad=0.02, label="ρ / ρ_Au,core")

    # B2: Au-Pd Real-Space Equatorial Slice
    ax_b1 = fig.add_subplot(gs[1, 1])
    eq_c = ext_info["eq_norm"][c - hw_xy : c + hw_xy + 1, c - hw_xy : c + hw_xy + 1].T
    im_b1 = ax_b1.imshow(eq_c, origin="lower", cmap="magma", vmin=0.0, vmax=1.18, extent=ext_xy)
    rc = ext_info["rc_nm"]
    ax_b1.plot(rc * np.cos(th_p), rc * np.sin(th_p), "-", color="#4cc9f0", lw=2.1)
    ax_b1.set_xlabel("x (nm)", fontsize=9.5); ax_b1.set_ylabel("y (nm)", fontsize=9.5)
    ax_b1.set_title(
        f"B2. Au-Pd Real-Space Equatorial ρ(x, y, 0)\nCross-Section W = {ext_info['eq_mean_diam_0p5_nm']:.1f} nm (m=4: {ext_info['m4_contour_pct']:.1f}%)",
        fontsize=9.8, fontweight="bold",
    )
    fig.colorbar(im_b1, ax=ax_b1, shrink=0.82, pad=0.02, label="ρ / ρ_Au,core")

    # B3: Au Bipyramids 30-100 Plotted on the EXACT SAME nm Window for Direct Size Contrast!
    ax_b2 = fig.add_subplot(gs[1, 2])
    rho30 = bp30["rho"] / (bp30["u_stats"]["core_median_rho"] + 1e-12)
    im_b2 = ax_b2.imshow(
        rho30[c - hw_xm : c + hw_xm + 1, c, c - hw_zm : c + hw_zm + 1].T,
        origin="lower", cmap="magma", vmin=0.0, vmax=1.18, extent=ext_xz,
    )
    ax_b2.set_xlabel("x (nm)", fontsize=9.5); ax_b2.set_ylabel("z along symmetry axis (nm)", fontsize=9.5)
    ax_b2.set_title(
        f"B3. Same-Scale Reference: Au Bipyramids 30-100\nD_vertex = {bp30['ext']['eq_max_diam_0p5_nm']:.1f} nm × L_0.5 = {bp30['ext']['length_0p5_nm']:.1f} nm",
        fontsize=9.8, fontweight="bold",
    )
    fig.colorbar(im_b2, ax=ax_b2, shrink=0.82, pad=0.02, label="ρ / ρ_bulk")

    # B4: Radial & Axial Core-Shell Electron-Density Profiles (Full + Split-Half Reproducibility)
    ax_b3 = fig.add_subplot(gs[1, 3])
    x_nm = vox_idx * dx
    for arr, ls, al, lb_z, lb_x in [
        (aupd_best["rho"], "-", 1.0, "Au-Pd Full Axial ρ(0,0,z)", "Au-Pd Full Transverse ρ(x,0,0)"),
        (aupd_best["rho_h1"], "--", 0.55, "Half-1 / Half-2 Axial", None),
        (aupd_best["rho_h2"], ":", 0.55, None, None),
    ]:
        rn = arr / (rho_ref + 1e-12)
        ax_b3.plot(x_nm, rn[c, c, :], ls=ls, lw=2.1 if al == 1.0 else 1.2, color="#1b9e77", alpha=al, label=lb_z)
        ax_b3.plot(x_nm, rn[:, c, c], ls=ls, lw=1.9 if al == 1.0 else 1.1, color="#d95f02", alpha=al, label=lb_x)
    ax_b3.axhline(1.0, color="#444444", ls=":", lw=0.9, label="Bulk Au core (1.00)")
    ax_b3.axhline(0.67, color="#7570b3", ls="-.", lw=1.0, label="Bulk Pd/Au e⁻ ratio (0.67)")
    ax_b3.set_xlim(-max_half_z, max_half_z); ax_b3.set_ylim(-0.04, 1.18)
    ax_b3.set_xlabel("Real-space coordinate z or x (nm)", fontsize=9.5)
    ax_b3.set_ylabel("Normalized Electron Density ρ / ρ_Au,core", fontsize=9.5)
    ax_b3.set_title("B4. Core–Shell Real-Space Density Profiles\nHigher-Z Au Core + Lower-Z Pd Shell Shoulder", fontsize=9.8, fontweight="bold")
    ax_b3.legend(fontsize=7.2, loc="upper right"); ax_b3.grid(alpha=0.25)

    fig.suptitle(
        f"Larger Sample 3D Reconstruction: Au-Pd Core-Shell Nanorods (runs 301–395, N={aupd_best['n_frames']:,}, {n}³, d_min = {d_min:.2f} nm) vs Au Bipyramids",
        fontsize=12.8, fontweight="bold",
    )
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def evaluate_bipyramid_sample(
    neo_root: Path,
    full_label: str,
    h1_label: str,
    h2_label: str,
    title_short: str,
) -> dict:
    src_h5 = neo_root / full_label / "reconstruction.h5"
    v_raw, v_clean, rho_full, w_full, attrs = load_pr_recon(src_h5)
    _, vh1_clean, rho_h1, wh1, _ = load_pr_recon(neo_root / h1_label / "reconstruction.h5")
    _, vh2_clean, rho_h2, wh2, _ = load_pr_recon(neo_root / h2_label / "reconstruction.h5")

    cs = float(attrs["coordinate_scale"])
    n = v_clean.shape[0]
    c_vec = np.full(3, 0.5 * (n - 1.0))
    dq = 1.0 / (cs * EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
    dx_nm = 1.0 / (n * dq)

    vh2_al, align_cc, deg = align_id5_fast(vh1_clean, vh2_clean)
    rm = Rotation.from_euler("z", deg, degrees=True).as_matrix()
    wh2_al = affine_transform(wh2, rm, offset=c_vec - rm @ c_vec, order=1, mode="constant", cval=0.0) if abs(deg) > 1e-6 else wh2

    rz_cc = compute_coherent_meridional_correlations(vh1_clean, wh1, vh2_al, wh2_al, cs, step_vox=6.0)
    vox_cc = compute_3d_voxel_split_half_cc(vh1_clean, wh1, vh2_al, wh2_al, cs, step_vox=6.0)
    u_stats = compute_real_space_uniformity_stats(rho_full, rho_h1, rho_h2, dx_nm)
    rho_h1_al, _, _ = align_real_space_d5(rho_full, rho_h1)
    rho_h2_al, _, _ = align_real_space_d5(rho_full, rho_h2)
    ext = measure_real_space_extent_0p5(rho_full, dx_nm, ref_pct=50.0)
    ext_h1 = measure_real_space_extent_0p5(rho_h1_al, dx_nm, ref_pct=50.0)
    ext_h2 = measure_real_space_extent_0p5(rho_h2_al, dx_nm, ref_pct=50.0)

    _, d_vox50 = find_threshold_crossing(vox_cc["q_nm_inv"].to_numpy(), vox_cc["voxel_cc_star"].to_numpy(), 0.50)
    _, d_vox143 = find_threshold_crossing(vox_cc["q_nm_inv"].to_numpy(), vox_cc["voxel_cc_half"].to_numpy(), 0.143)
    _, d_mer50 = find_threshold_crossing(rz_cc["q_nm_inv"].to_numpy(), rz_cc["id5_cc_star"].to_numpy(), 0.50)

    with h5py.File(src_h5, "r") as fh:
        n_frames = int(fh["frame_id"].shape[0])

    return {
        "src_h5": src_h5,
        "title_short": title_short,
        "n_frames": n_frames,
        "vol_raw": v_raw,
        "vol_clean": v_clean,
        "rho": rho_full,
        "rho_h1": rho_h1,
        "rho_h2": rho_h2,
        "weight": w_full,
        "cs": cs,
        "dx_nm": dx_nm,
        "vox_cc": vox_cc,
        "rz_cc": rz_cc,
        "u_stats": u_stats,
        "ext": ext,
        "ext_h1": ext_h1,
        "ext_h2": ext_h2,
        "align_cc": round(float(align_cc), 4),
        "d_vox_ccstar50": round(float(d_vox50), 2),
        "d_vox_cc143": round(float(d_vox143), 2),
        "d_merid_ccstar50": round(float(d_mer50), 2),
    }


def evaluate_aupd_sample(
    neo_root: Path,
    full_label: str,
    h1_label: str,
    h2_label: str,
    sym_label: str,
    is_ia: bool,
) -> dict:
    src_h5 = neo_root / full_label / "reconstruction.h5"
    v_raw, v_clean, rho_full, w_full, attrs = load_pr_recon(src_h5)
    vh1_raw, vh1_clean, rho_h1, wh1, _ = load_pr_recon(neo_root / h1_label / "reconstruction.h5")
    vh2_raw, vh2_clean, rho_h2, wh2, _ = load_pr_recon(neo_root / h2_label / "reconstruction.h5")

    if is_ia:
        v_raw, v_clean, rho_full, w_full = canonicalize_ia_volume_pair(v_raw, v_clean, rho_full, w_full)
        vh1_raw, vh1_clean, rho_h1, wh1 = canonicalize_ia_volume_pair(vh1_raw, vh1_clean, rho_h1, wh1)
        vh2_raw, vh2_clean, rho_h2, wh2 = canonicalize_ia_volume_pair(vh2_raw, vh2_clean, rho_h2, wh2)

    cs = float(attrs["coordinate_scale"])
    n = v_clean.shape[0]
    c_vec = np.full(3, 0.5 * (n - 1.0))
    dq = 1.0 / (cs * EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
    dx_nm = 1.0 / (n * dq)

    max_deg = 360.0 if is_ia else 90.0
    n_steps = 72 if is_ia else 45
    vh2_al, align_cc, deg, flip_z = align_around_z_general(vh1_clean, vh2_clean, max_deg=max_deg, n_steps=n_steps)
    wh2_src = wh2[:, :, ::-1] if flip_z else wh2
    rho2_src = rho_h2[:, :, ::-1] if flip_z else rho_h2
    if abs(deg) > 1e-6:
        rm = Rotation.from_euler("z", deg, degrees=True).as_matrix()
        wh2_al = affine_transform(wh2_src, rm, offset=c_vec - rm @ c_vec, order=1, mode="constant", cval=0.0)
        rho_h2_al = affine_transform(rho2_src, rm, offset=c_vec - rm @ c_vec, order=1, mode="constant", cval=0.0)
    else:
        wh2_al = wh2_src
        rho_h2_al = rho2_src

    # Real-space split-half correlation
    real_cc = float(
        np.dot(rho_h1.ravel().astype(np.float64), rho_h2_al.ravel().astype(np.float64))
        / ((np.linalg.norm(rho_h1) + 1e-12) * (np.linalg.norm(rho_h2_al) + 1e-12))
    )

    rz_cc = compute_coherent_meridional_correlations(vh1_clean, wh1, vh2_al, wh2_al, cs, step_vox=6.0)
    vox_cc = compute_3d_voxel_split_half_cc(vh1_clean, wh1, vh2_al, wh2_al, cs, step_vox=6.0)
    ext = measure_real_space_extent_0p5(rho_full, dx_nm, ref_pct=80.0)

    _, d_vox50 = find_threshold_crossing(vox_cc["q_nm_inv"].to_numpy(), vox_cc["voxel_cc_star"].to_numpy(), 0.50)
    _, d_vox143 = find_threshold_crossing(vox_cc["q_nm_inv"].to_numpy(), vox_cc["voxel_cc_half"].to_numpy(), 0.143)
    _, d_mer50 = find_threshold_crossing(rz_cc["q_nm_inv"].to_numpy(), rz_cc["id5_cc_star"].to_numpy(), 0.50)

    with h5py.File(src_h5, "r") as fh:
        n_frames = int(fh["frame_id"].shape[0])

    return {
        "src_h5": src_h5,
        "sym_label": sym_label,
        "n_frames": n_frames,
        "vol_raw": v_raw,
        "vol_clean": v_clean,
        "rho": rho_full,
        "rho_h1": rho_h1,
        "rho_h2": rho_h2_al,
        "weight": w_full,
        "cs": cs,
        "dx_nm": dx_nm,
        "vox_cc": vox_cc,
        "rz_cc": rz_cc,
        "ext": ext,
        "real_space_split_half_cc": round(real_cc, 4),
        "align_cc": round(float(align_cc), 4),
        "d_vox_ccstar50": round(float(d_vox50), 2),
        "d_vox_cc143": round(float(d_vox143), 2),
        "d_merid_ccstar50": round(float(d_mer50), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bipyramids-only", action="store_true")
    args = parser.parse_args()

    repo_dir = THIS_DIR.parents[1]
    outputs_dir = THIS_DIR / "outputs"
    cfg = load_config((repo_dir / args.config).resolve() if not args.config.is_absolute() else args.config)
    neo_root = cfg.reconstruction_dir / "neoemc_3d"

    print("Evaluating Au bipyramids 20-70 (N=2,204, 483^3 True-D5h UD-PR-ID5)...", flush=True)
    bp20 = evaluate_bipyramid_sample(
        neo_root,
        "sz16_bp20_70_full_d5h_udpr_wideq480_ia_to_id5",
        "sz16_bp20_70_half1_d5h_udpr_wideq480_ia_to_id5",
        "sz16_bp20_70_half2_d5h_udpr_wideq480_ia_to_id5",
        "Au Bipyramids 20-70",
    )

    print("Evaluating Au bipyramids 30-100 (N=3,158, 483^3 True-D5h UD-PR-ID5)...", flush=True)
    bp30 = evaluate_bipyramid_sample(
        neo_root,
        "sz16_highres_full_d5h_udpr_wideq480_ia_to_id5",
        "sz16_highres_half1_d5h_udpr_wideq480_ia_to_id5",
        "sz16_highres_half2_d5h_udpr_wideq480_ia_to_id5",
        "Au Bipyramids 30-100",
    )

    fig14_path = outputs_dir / "fig14_both_bipyramid_samples_intensity_and_realspace.png"
    print(f"Rendering {fig14_path}...", flush=True)
    render_fig14_both_bipyramids(bp20, bp30, fig14_path)

    export_share_package(
        THIS_DIR / "share_bipyramid_20_70_id5_3d_recon",
        "bipyramid_20_70_id5_3d_recon_N2204.h5",
        "Au pentagonal bipyramids 20-70 (unpumped ground state, EuXFEL SPB/SFX p010572)",
        "D5h (pentagonal bipyramid: D5 + horizontal mirror z -> -z, without 3D inversion)",
        bp20["src_h5"],
        outputs_dir / "sz16_bp20_70_metadata.parquet",
        bp20["vol_raw"],
        bp20["vol_clean"],
        bp20["rho"],
        bp20["weight"],
        bp20["cs"],
        bp20["dx_nm"],
        bp20["vox_cc"],
        bp20["rz_cc"],
        fig14_path,
    )

    if args.bipyramids_only:
        print("Completed --bipyramids-only evaluation & Fig 14!", flush=True)
        return

    print("Evaluating Au-Pd core-shell nanorods (ID4H and IA, N=3,052, 483^3)...", flush=True)
    aupd_id4h = evaluate_aupd_sample(
        neo_root,
        "sz16_aupd_full_id4h_pr_wideq480",
        "sz16_aupd_half1_id4h_pr_wideq480",
        "sz16_aupd_half2_id4h_pr_wideq480",
        "ID4H (D4h Cuboid)",
        is_ia=False,
    )
    aupd_ia = evaluate_aupd_sample(
        neo_root,
        "sz16_aupd_full_pr_wideq480",
        "sz16_aupd_half1_pr_wideq480",
        "sz16_aupd_half2_pr_wideq480",
        "IA (Unconstrained)",
        is_ia=True,
    )

    # Choose higher Split-Half reproducibility model as primary Au-Pd showcase, keeping alt on plot
    if aupd_id4h["d_vox_ccstar50"] <= aupd_ia["d_vox_ccstar50"]:
        aupd_best, aupd_alt = aupd_id4h, aupd_ia
    else:
        aupd_best, aupd_alt = aupd_ia, aupd_id4h

    fig15_path = outputs_dir / "fig15_aupd_coreshell_nanorod_intensity_and_realspace.png"
    print(f"Rendering {fig15_path}...", flush=True)
    render_fig15_aupd_and_comparison(aupd_best, aupd_alt, bp30, bp20, fig15_path)

    print("Exporting Au-Pd shareable package...", flush=True)
    export_share_package(
        THIS_DIR / "share_aupd_nanorod_3d_recon",
        "aupd_coreshell_nanorod_3d_recon_N3052.h5",
        "Au-Pd core-shell nanorods (unpumped ground state, runs 301-395, EuXFEL SPB/SFX p010572)",
        aupd_best["sym_label"],
        aupd_best["src_h5"],
        outputs_dir / "sz16_aupd_metadata.parquet",
        aupd_best["vol_raw"],
        aupd_best["vol_clean"],
        aupd_best["rho"],
        aupd_best["weight"],
        aupd_best["cs"],
        aupd_best["dx_nm"],
        aupd_best["vox_cc"],
        aupd_best["rz_cc"],
        fig15_path,
    )

    fsc_tbl = pl.DataFrame({
        "r_vox": bp30["vox_cc"]["r_vox"],
        "q_nm_inv": bp30["vox_cc"]["q_nm_inv"],
        "d_full_nm": 1.0 / bp30["vox_cc"]["q_nm_inv"],
        "bp20_70_voxel_cc_half": bp20["vox_cc"]["voxel_cc_half"],
        "bp20_70_voxel_cc_star": bp20["vox_cc"]["voxel_cc_star"],
        "bp20_70_merid_cc_star": bp20["rz_cc"]["id5_cc_star"],
        "bp30_100_voxel_cc_half": bp30["vox_cc"]["voxel_cc_half"],
        "bp30_100_voxel_cc_star": bp30["vox_cc"]["voxel_cc_star"],
        "bp30_100_merid_cc_star": bp30["rz_cc"]["id5_cc_star"],
        "aupd_id4h_voxel_cc_half": aupd_id4h["vox_cc"]["voxel_cc_half"],
        "aupd_id4h_voxel_cc_star": aupd_id4h["vox_cc"]["voxel_cc_star"],
        "aupd_id4h_merid_cc_star": aupd_id4h["rz_cc"]["id5_cc_star"],
        "aupd_ia_voxel_cc_star": aupd_ia["vox_cc"]["voxel_cc_star"],
    })
    fsc_csv = outputs_dir / "multi_sample_split_half_fsc.csv"
    fsc_tbl.write_csv(fsc_csv)

    def _clean_ext(e: dict) -> dict:
        return {k: v for k, v in e.items() if k not in ("rc_nm", "eq_norm", "z_prof_norm", "rho_ref")}

    summary = {
        "au_bipyramids_20_70": {
            "n_frames": bp20["n_frames"],
            "dx_nm": round(bp20["dx_nm"], 4),
            "d_vox_ccstar50_nm": bp20["d_vox_ccstar50"],
            "d_vox_cc143_nm": bp20["d_vox_cc143"],
            "d_merid_ccstar50_nm": bp20["d_merid_ccstar50"],
            "cv_interior_core_pct": round(100.0 * bp20["u_stats"]["cv_interior_core"], 2),
            "real_space_split_half_cc": round(float(bp20["u_stats"]["split_half_real_space_cc"]), 4),
            "geometry_0p5": _clean_ext(bp20["ext"]),
        },
        "au_bipyramids_30_100": {
            "n_frames": bp30["n_frames"],
            "dx_nm": round(bp30["dx_nm"], 4),
            "d_vox_ccstar50_nm": bp30["d_vox_ccstar50"],
            "d_vox_cc143_nm": bp30["d_vox_cc143"],
            "d_merid_ccstar50_nm": bp30["d_merid_ccstar50"],
            "cv_interior_core_pct": round(100.0 * bp30["u_stats"]["cv_interior_core"], 2),
            "real_space_split_half_cc": round(float(bp30["u_stats"]["split_half_real_space_cc"]), 4),
            "geometry_0p5": _clean_ext(bp30["ext"]),
        },
        "aupd_coreshell_nanorods_id4h": {
            "n_frames": aupd_id4h["n_frames"],
            "dx_nm": round(aupd_id4h["dx_nm"], 4),
            "d_vox_ccstar50_nm": aupd_id4h["d_vox_ccstar50"],
            "d_vox_cc143_nm": aupd_id4h["d_vox_cc143"],
            "d_merid_ccstar50_nm": aupd_id4h["d_merid_ccstar50"],
            "real_space_split_half_cc": aupd_id4h["real_space_split_half_cc"],
            "geometry_0p5": _clean_ext(aupd_id4h["ext"]),
        },
        "aupd_coreshell_nanorods_ia": {
            "n_frames": aupd_ia["n_frames"],
            "d_vox_ccstar50_nm": aupd_ia["d_vox_ccstar50"],
            "d_vox_cc143_nm": aupd_ia["d_vox_cc143"],
            "d_merid_ccstar50_nm": aupd_ia["d_merid_ccstar50"],
            "real_space_split_half_cc": aupd_ia["real_space_split_half_cc"],
            "geometry_0p5": _clean_ext(aupd_ia["ext"]),
        },
        "primary_aupd_model": aupd_best["sym_label"],
    }
    summ_json = outputs_dir / "multi_sample_3d_comparison_summary.json"
    summ_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary:\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
