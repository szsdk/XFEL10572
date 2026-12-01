"""Evaluate 3D NeoEMC convergence, split-half FSC / CC_aniso, and render scientific visualizations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import emcfile as ef
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import mc_spi
import numpy as np
import polars as pl
from scipy.ndimage import affine_transform
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.fitting import FiveFoldBipyramid, nm_to_model_length


def load_recon(h5_path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    with h5py.File(h5_path, "r") as fh:
        inten = fh["intensity"][:].astype(np.float32)
        weight = fh["weight"][:].astype(np.float32) if "weight" in fh else (inten > 0).astype(np.float32)
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in fh.attrs.items()}
    return inten, weight, attrs


def rotate_volume(vol: np.ndarray, rot_matrix: np.ndarray, order: int = 1) -> np.ndarray:
    """Rotate cubic volume around its geometric center (N-1)/2 using R (output_coords -> input_coords)."""
    c = 0.5 * (np.asarray(vol.shape, dtype=np.float64) - 1.0)
    offset = c - rot_matrix @ c
    return affine_transform(vol, rot_matrix, offset=offset, order=order, mode="constant", cval=0.0)


def principal_long_axis_rotation(inten: np.ndarray, r_min_vox: float = 17.0, r_max_vox: float = 48.0) -> np.ndarray:
    """Find rotation R mapping canonical frame (long axis = axis 1 / y) into raw volume coordinates."""
    n = inten.shape[0]
    c = 0.5 * (n - 1.0)
    z, y, x = np.indices(inten.shape, dtype=np.float64) - c
    rr = np.sqrt(x * x + y * y + z * z)
    shell = (rr >= r_min_vox) & (rr <= r_max_vox) & (inten > 0)
    vals = inten[shell].astype(np.float64)
    # Subtract spherical median per thin radial shell to isolate oblate equatorial disc
    w = np.clip(vals - np.percentile(vals, 50.0), 0.0, None)
    pts = np.column_stack([z[shell], y[shell], x[shell]])  # array axes (0, 1, 2)
    quad = (pts * w[:, None]).T @ pts / (w.sum() + 1e-12)
    eigvals, eigvecs = np.linalg.eigh(quad)
    # Minimum-variance eigenvector of oblate reciprocal disc is the real-space long axis!
    u_long = eigvecs[:, 0]
    if u_long[1] < 0:
        u_long = -u_long
    e1 = eigvecs[:, 2]
    e2 = np.cross(u_long, e1)
    e2 /= np.linalg.norm(e2) + 1e-12
    e1 = np.cross(e2, u_long)
    # Columns of R map canonical axes (axis0=e1, axis1=u_long, axis2=e2) to raw array axes
    rot_mat = np.column_stack([e1, u_long, e2])
    if np.linalg.det(rot_mat) < 0:
        rot_mat[:, 2] = -rot_mat[:, 2]
    return rot_mat


def align_half2_to_half1(h1_canon: np.ndarray, h2_canon: np.ndarray) -> tuple[np.ndarray, float]:
    """Align h2_canon to h1_canon using ONLY inner-mid shells r_vox in [18, 52] (3 rigid DOFs)."""
    n = h1_canon.shape[0]
    c = 0.5 * (n - 1.0)
    # Downsample 2x for fast coarse roll/flip search
    s1 = np.log1p(np.clip(h1_canon[::2, ::2, ::2], 0, None))
    s2 = np.log1p(np.clip(h2_canon[::2, ::2, ::2], 0, None))
    ns = s1.shape[0]
    cs = 0.5 * (ns - 1.0)
    zz, yy, xx = np.indices(s1.shape, dtype=np.float64) - cs
    rr = np.sqrt(xx * xx + yy * yy + zz * zz)
    mask = (rr >= 9.0) & (rr <= 26.0)
    # Subtract spherical shell mean on s1
    r_int = rr.astype(int)
    s1_aniso = s1.copy()
    for rb in range(9, 27):
        m = r_int == rb
        if m.sum() > 5:
            s1_aniso[m] -= s1[m].mean()
    v1 = s1_aniso[mask]
    v1 -= v1.mean()
    n1 = np.linalg.norm(v1) + 1e-12

    def score_rot(r_mat: np.ndarray) -> float:
        sr = rotate_volume(s2, r_mat, order=1)
        v2 = sr[mask] - sr[mask].mean()
        return float(np.dot(v1, v2) / (n1 * (np.linalg.norm(v2) + 1e-12)))

    best_cc = -2.0
    best_r = np.eye(3)
    for flip in [False, True]:
        base_flip = Rotation.from_euler("x", 180.0 if flip else 0.0, degrees=True).as_matrix()
        for deg in np.linspace(0.0, 355.0, 72):
            rm = base_flip @ Rotation.from_euler("y", deg, degrees=True).as_matrix()
            cc = score_rot(rm)
            if cc > best_cc:
                best_cc = cc
                best_r = rm

    # Local 3D Euler refinement around best_r
    def neg_obj(d_euler: np.ndarray) -> float:
        rm = best_r @ Rotation.from_rotvec(d_euler).as_matrix()
        return -score_rot(rm)

    opt = minimize(neg_obj, np.zeros(3), method="Nelder-Mead", options={"maxiter": 80, "xatol": 1e-3})
    final_r = best_r @ Rotation.from_rotvec(opt.x).as_matrix()
    return rotate_volume(h2_canon, final_r, order=3), float(-opt.fun)


def compute_shell_correlations(
    vol1: np.ndarray, vol2: np.ndarray, coord_scale: float, wavelength_nm: float = 0.20664032, ewald_rad: float = 8500.0
) -> pl.DataFrame:
    n = vol1.shape[0]
    c = 0.5 * (n - 1.0)
    zz, yy, xx = np.indices(vol1.shape, dtype=np.float64) - c
    rr_vox = np.sqrt(xx * xx + yy * yy + zz * zz)
    shell_edges = np.arange(16.0, 126.0, 3.0)
    rows = []
    for a, b in zip(shell_edges[:-1], shell_edges[1:]):
        m = (rr_vox >= a) & (rr_vox < b) & (vol1 > 0) & (vol2 > 0)
        if m.sum() < 50:
            continue
        x1 = vol1[m].astype(np.float64)
        x2 = vol2[m].astype(np.float64)
        # Standard FSC (intensity inner product)
        fsc = float(np.dot(x1, x2) / (np.linalg.norm(x1) * np.linalg.norm(x2) + 1e-12))
        # Spherical-mean-subtracted anisotropic correlation on log(1 + I/median)
        med1, med2 = np.median(x1) + 1e-12, np.median(x2) + 1e-12
        l1 = np.log1p(x1 / med1)
        l2 = np.log1p(x2 / med2)
        l1 -= l1.mean()
        l2 -= l2.mean()
        cc_aniso = float(np.dot(l1, l2) / (np.linalg.norm(l1) * np.linalg.norm(l2) + 1e-12))
        # Full-dataset Spearman-Brown / CC* estimate: 2 * CC_half / (1 + CC_half)
        cc_star = float(2.0 * cc_aniso / (1.0 + max(cc_aniso, 0.0))) if cc_aniso > 0 else cc_aniso

        r_vox_mid = 0.5 * (a + b)
        r_det = r_vox_mid / coord_scale
        q_cryst_nm_inv = r_det / (ewald_rad * wavelength_nm)  # 1/d (full period)
        d_full_nm = 1.0 / q_cryst_nm_inv
        d_half_nm = 0.5 * d_full_nm
        rows.append({
            "r_vox": round(r_vox_mid, 2),
            "r_det_px": round(r_det, 2),
            "q_nm_inv": round(q_cryst_nm_inv, 5),
            "d_full_period_nm": round(d_full_nm, 2),
            "d_half_period_nm": round(d_half_nm, 2),
            "fsc_half": round(fsc, 4),
            "cc_aniso_half": round(cc_aniso, 4),
            "cc_aniso_full_est": round(cc_star, 4),
            "n_voxels": int(m.sum()),
        })
    return pl.DataFrame(rows)


def compute_ensemble_analytical_slices(
    strat_d: pl.DataFrame, grid_n: int, coord_scale: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate polydisperse 2D orthogonal slices averaged over 20 quantile-matched particles from Strategy D."""
    c = 0.5 * (grid_n - 1.0)
    g1d = (np.arange(grid_n, dtype=np.float64) - c) / coord_scale
    ga, gb = np.meshgrid(g1d, g1d, indexing="ij")
    z0 = np.zeros_like(ga)

    # Sample 16 quantiles of Strategy D sorted by aspect_ratio (x 2 roll angles = 32 models)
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

    def eval_plane(x, y, z):
        pts = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
        fdet = ef.Detector(pts, np.ones(len(pts)), np.zeros(len(pts), dtype=np.uint8), 1700.0, 8500.0)
        amps = np.asarray(mc_spi.transform_sample(fdet, composers, backend="cpu"))
        inten = np.mean(np.abs(amps) ** 2, axis=0).reshape(grid_n, grid_n)
        return inten.astype(np.float32)

    # Canonical convention: axis 0 = x_1, axis 1 = long axis y, axis 2 = x_2
    sl_merid1 = eval_plane(ga, gb, z0)   # (x_1, y_long, 0) -> shape (N, N) with axis 1 = y_long
    sl_equat = eval_plane(ga, z0, gb)    # (x_1, 0, x_2)
    sl_merid2 = eval_plane(z0, ga, gb)   # (0, y_long, x_2) -> axis 0 = y_long
    return sl_merid1, sl_equat, sl_merid2


def make_fig3_convergence_validation(
    cfg,
    analysis_dir: Path,
    canon_d: np.ndarray,
    canon_c: np.ndarray,
    canon_b: np.ndarray,
    canon_a: np.ndarray,
    fsc_df: pl.DataFrame,
    theo_merid: np.ndarray,
    coord_scale: float,
) -> Path:
    neo_root = cfg.reconstruction_dir / "neoemc_3d"
    hist_d = pl.read_csv(neo_root / "sz16_representative_stratified_1000/convergence.csv")
    hist_h1 = pl.read_csv(neo_root / "sz16_representative_half1_500/convergence.csv")
    hist_h2 = pl.read_csv(neo_root / "sz16_representative_half2_500/convergence.csv")
    hist_b = pl.read_csv(neo_root / "sz16_control_brightest_1000/convergence.csv")

    fig = plt.figure(figsize=(16.5, 11.8), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.08])

    # Panel A: Convergence Telemetry
    ax_a = fig.add_subplot(gs[0, 0])
    it = hist_d["iteration"].to_numpy()
    rms_d = np.array([float(x) if x != "" and x is not None else np.nan for x in hist_d["rel_rms_change"]])
    ax_a.semilogy(it, rms_d, "o-", ms=3.5, lw=1.8, color="#1b9e77", label="Rel. RMS ΔI/I (Strategy D, N=1,000)")
    ax_a.axvspan(35, 54, color="#1b9e77", alpha=0.10, label="Converged ensemble plateau (ΔI/I ≈ 1.7%)")
    ax_a.axvspan(58, 60, color="#7570b3", alpha=0.14, label="Fixed-(β=0.073, qdiv=12) high-q sharpening")
    ax_a.set_xlabel("EMC Iteration", fontsize=10)
    ax_a.set_ylabel("Relative RMS model change ||ΔI|| / ||I||", fontsize=10, color="#1b9e77")
    ax_a.tick_params(axis="y", labelcolor="#1b9e77")
    ax_a.grid(alpha=0.25, which="both")

    ax_a2 = ax_a.twinx()
    ax_a2.plot(it, hist_d["shell_aniso_cv"].to_numpy(), "-", lw=2.0, color="#d95f02", label="3D Shell Anisotropy CV (Strategy D)")
    ax_a2.plot(hist_h1["iteration"].to_numpy(), hist_h1["shell_aniso_cv"].to_numpy(), "--", lw=1.4, color="#7570b3", label="Split-Half 1 & 2 Anisotropy CV")
    ax_a2.plot(hist_h2["iteration"].to_numpy(), hist_h2["shell_aniso_cv"].to_numpy(), ":", lw=1.5, color="#7570b3")
    ax_a2.set_ylabel("Mid-q 3D Shell Anisotropy CV (σ/μ)", fontsize=10, color="#d95f02")
    ax_a2.tick_params(axis="y", labelcolor="#d95f02")

    lines1, labels1 = ax_a.get_legend_handles_labels()
    lines2, labels2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(lines1 + lines2, labels1 + labels2, fontsize=8.1, loc="center right", frameon=True)
    ax_a.set_title("A. NeoEMC 3D Annealing & Fixed-Point Convergence Telemetry", fontsize=11, fontweight="bold")

    # Panel B: Gold-Standard Split-Half FSC & Spherical-Mean-Subtracted CC_aniso
    ax_b = fig.add_subplot(gs[0, 1])
    q_nm = fsc_df["q_nm_inv"].to_numpy()
    ax_b.plot(q_nm, fsc_df["fsc_half"].to_numpy(), "s--", ms=4, lw=1.6, color="#636363", label="Standard Split-Half FSC(q) (unsubtracted)")
    ax_b.plot(q_nm, fsc_df["cc_aniso_half"].to_numpy(), "o-", ms=4.5, lw=2.2, color="#d95f02", label="Anisotropic Split-Half CC_aniso(q) (shell-mean subtracted!)")
    ax_b.plot(q_nm, fsc_df["cc_aniso_full_est"].to_numpy(), "-", lw=1.8, color="#1b9e77", label="Full-Dataset Anisotropic CC*(q) = 2 CC_1/2 / (1 + CC_1/2)")
    ax_b.axhline(0.5, color="#1b9e77", ls=":", lw=1.3, label="CC* = 0.5 / CC_1/2 = 0.143 thresholds")
    ax_b.axhline(0.143, color="#d95f02", ls=":", lw=1.3)
    ax_b.axvline(52.0 / coord_scale / (8500.0 * 0.20664032), color="#377eb8", ls="-.", lw=1.2, alpha=0.7, label="Alignment cutoff (q > 0.058 nm⁻¹ out-of-sample!)")
    ax_b.set_ylim(-0.1, 1.05)
    ax_b.set_xlabel("Spatial frequency q = 1/d (nm⁻¹; full-period resolution d = 1/q)", fontsize=10)
    ax_b.set_ylabel("Shell Correlation (Half-1 N=500 vs Half-2 N=500)", fontsize=10)
    ax_b.set_title("B. Independent Split-Half 3D Reproducibility (Disjoint Seeds & Frames)", fontsize=11, fontweight="bold")
    ax_b.legend(fontsize=8.0, loc="lower left", frameon=True)
    ax_b.grid(alpha=0.25)

    # Top axis with full-period resolution d (nm)
    ax_b_top = ax_b.twiny()
    ax_b_top.set_xlim(ax_b.get_xlim())
    d_ticks = np.array([40.0, 25.0, 18.0, 14.0, 10.0, 8.0])
    q_ticks = 1.0 / d_ticks
    valid_t = (q_ticks >= ax_b.get_xlim()[0]) & (q_ticks <= ax_b.get_xlim()[1])
    ax_b_top.set_xticks(q_ticks[valid_t], [f"{d:.0f} nm" for d in d_ticks[valid_t]], fontsize=8.5)
    ax_b_top.set_xlabel("Full-period crystallographic resolution d = 1/q", fontsize=9)

    # Panel C: Strategy Comparison Meridional Slices (1x4 subgrid inside gs[1, 0])
    sub_gs = gs[1, 0].subgridspec(1, 4, wspace=0.06)
    n = canon_d.shape[0]
    c = n // 2
    q_max_nm = (c / coord_scale) / (8500.0 * 0.20664032)
    ext = [-q_max_nm, q_max_nm, -q_max_nm, q_max_nm]

    slices_cmp = [
        (canon_a[:, :, c].T, "Strategy A\nBaseline 14,354\n(gap streaks & blur)"),
        (canon_b[:, :, c].T, "Strategy B\nTop-1,000 Brightest\n(sphere/cluster bias)"),
        (canon_c[:, :, c].T, "Strategy C\nClean Unstrat. 1,916\n(4.4× polar excess)"),
        (canon_d[:, :, c].T, "Strategy D (Chosen)\nStratified 1,000\n(sharp X-flares + fringes)"),
    ]
    for idx, (sl, ttl) in enumerate(slices_cmp):
        ax_s = fig.add_subplot(sub_gs[0, idx])
        pos = sl[sl > 0]
        disp = np.clip(sl, 0, None) ** 0.20
        vmax = float(np.percentile(pos ** 0.20, 99.6)) if len(pos) else 1.0
        ax_s.imshow(disp, origin="lower", cmap="inferno", vmin=0, vmax=vmax, extent=ext)
        ax_s.set_title(ttl, fontsize=8.6, fontweight="bold" if idx == 3 else "normal")
        ax_s.set_xlabel("q_⊥ (nm⁻¹)", fontsize=8)
        if idx == 0:
            ax_s.set_ylabel("q_∥ along long axis (nm⁻¹)", fontsize=8.5)
        else:
            ax_s.set_yticks([])

    # Panel D: Quantitative Axial vs Equatorial Profiles (Reconstructed vs Polydisperse Analytical Bipyramid)
    ax_d = fig.add_subplot(gs[1, 1])
    # Extract axial profile along q_parallel (axis 1) and equatorial profile along q_perp (axes 0 & 2)
    merid_d = 0.5 * (canon_d[:, :, c] + canon_d[c, :, :].T)  # axis 0 = perp, axis 1 = parallel
    r_idx = np.arange(17, 122)
    q_axis = (r_idx / coord_scale) / (8500.0 * 0.20664032)

    # Average narrow +/-2 voxel strip to capture principal-axis profiles cleanly
    eq_exp = 0.5 * (merid_d[c + r_idx, c - 2 : c + 3].mean(axis=1) + merid_d[c - r_idx, c - 2 : c + 3].mean(axis=1))
    ax_exp = 0.5 * (merid_d[c - 2 : c + 3, c + r_idx].mean(axis=0) + merid_d[c - 2 : c + 3, c - r_idx].mean(axis=0))

    eq_theo = 0.5 * (theo_merid[c + r_idx, c - 2 : c + 3].mean(axis=1) + theo_merid[c - r_idx, c - 2 : c + 3].mean(axis=1))
    ax_theo = 0.5 * (theo_merid[c - 2 : c + 3, c + r_idx].mean(axis=0) + theo_merid[c - 2 : c + 3, c - r_idx].mean(axis=0))
    scale_t = eq_exp[2] / (eq_theo[2] + 1e-12)

    ax_d.semilogy(q_axis, eq_exp, "-", lw=2.2, color="#d95f02", label="NeoEMC Equatorial I(q_⊥) (D ≈ 29.6 nm)")
    ax_d.semilogy(q_axis, eq_theo * scale_t, "--", lw=1.6, color="#d95f02", alpha=0.75, label="Analytical Ensemble Equatorial I(q_⊥)")
    ax_d.semilogy(q_axis, ax_exp, "-", lw=2.2, color="#1b9e77", label="NeoEMC Longitudinal I(q_∥) (L ≈ 79 nm)")
    ax_d.semilogy(q_axis, ax_theo * scale_t, "--", lw=1.6, color="#1b9e77", alpha=0.75, label="Analytical Ensemble Longitudinal I(q_∥)")
    ax_d.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=10)
    ax_d.set_ylabel("Intensity (arb. photon units, log scale)", fontsize=10)
    ax_d.set_title("D. Equatorial vs Longitudinal Reciprocal Profiles (Data vs Physical Model)", fontsize=11, fontweight="bold")
    ax_d.legend(fontsize=8.2, loc="upper right", frameon=True)
    ax_d.grid(alpha=0.25, which="both")

    fig.suptitle(
        "NeoEMC 3D Reconstruction Validation: Convergence, Split-Half Reproducibility & Strategy Ablation",
        fontsize=13.5,
        fontweight="bold",
    )
    out = analysis_dir / "fig3_convergence_and_validation.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def _render_shaded_isosurface(ax, vol: np.ndarray, coord_scale: float, elev: float, azim: float, title: str, cut_octant: bool = False) -> None:
    """Render nested translucent + core shaded 3D marching-cubes isosurfaces in physical q (nm^-1)."""
    from scipy.ndimage import gaussian_filter

    # Reorder axes from (q_perp1, q_parallel, q_perp2) -> (x=q_perp1, y=q_perp2, z=q_parallel vertical!)
    v_lin = np.transpose(np.clip(vol, 0.0, None), (0, 2, 1))
    # Sub-speckle 1.1-voxel regularization (~0.2x longitudinal fringe width) suppresses single-photon outer dust
    # for clean surface triangulation while keeping 2D slices in Panels A-C 100% unsmoothed!
    v_reg = gaussian_filter(v_lin, sigma=1.1) ** 0.20
    vs = v_reg[::2, ::2, ::2].copy()
    n_s = vs.shape[0]
    cs = 0.5 * (n_s - 1.0)
    ix, iy, iz = np.indices(vs.shape)
    q_step = (2.0 / coord_scale) / (8500.0 * 0.20664032)
    rr_q = np.sqrt((ix - cs) ** 2 + (iy - cs) ** 2 + (iz - cs) ** 2) * q_step
    vs[rr_q > 0.115] = 0.0
    if cut_octant:
        # Front-half cutaway (y < cs) to expose inner oblate disc, 1st dark gap & biconical X-flare!
        vs[:, : int(cs), :] = 0.0

    peak = float(vs.max())
    levels = [
        (0.42 * peak, "#4cc9f0", 0.20),
        (0.56 * peak, "#f9c74f", 0.42),
        (0.74 * peak, "#f94144", 0.88),
    ]
    light_dir = np.array([0.45, -0.55, 0.70])
    light_dir /= np.linalg.norm(light_dir)

    for lvl, hex_col, alpha in levels:
        if lvl <= 0 or lvl >= peak:
            continue
        verts, faces, normals, _ = marching_cubes(vs, level=lvl, spacing=(q_step, q_step, q_step))
        verts -= cs * q_step
        tri = verts[faces]
        fnorm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fnorm /= np.linalg.norm(fnorm, axis=1, keepdims=True) + 1e-12
        shade = 0.42 + 0.58 * np.abs(fnorm @ light_dir)
        base_rgb = np.array(matplotlib.colors.to_rgb(hex_col))
        fcols = np.column_stack([np.clip(base_rgb[None, :] * shade[:, None], 0, 1), np.full(len(faces), alpha)])
        poly = Poly3DCollection(tri, facecolors=fcols, edgecolors="none")
        ax.add_collection3d(poly)

    lim = 0.105
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("q_x (nm⁻¹)", fontsize=8.5, labelpad=-2)
    ax.set_ylabel("q_y (nm⁻¹)", fontsize=8.5, labelpad=-2)
    ax.set_zlabel("q_∥ (nm⁻¹)", fontsize=8.5, labelpad=-2)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9.8, fontweight="bold")


def make_fig4_3d_visualization(
    canon_d: np.ndarray,
    theo_merid1: np.ndarray,
    theo_equat: np.ndarray,
    coord_scale: float,
    analysis_dir: Path,
) -> Path:
    n = canon_d.shape[0]
    c = n // 2
    q_max_nm = (c / coord_scale) / (8500.0 * 0.20664032)
    ext = [-q_max_nm, q_max_nm, -q_max_nm, q_max_nm]

    fig = plt.figure(figsize=(17.0, 11.2), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig)

    # Top Row: Canonical 2D Reciprocal-Space Slices (Meridional 1, Meridional 2, Equatorial)
    # Note: canon_d has axes (q_perp1, q_parallel, q_perp2); transpose meridional so vertical y-axis is q_parallel!
    merid_1 = canon_d[:, :, c].T  # (q_parallel, q_perp1)
    merid_2 = canon_d[c, :, :]    # (q_parallel, q_perp2)
    equat   = canon_d[:, c, :]    # (q_perp1, q_perp2)

    pos_all = canon_d[canon_d > 0] ** 0.20
    vmax = float(np.percentile(pos_all, 99.7))
    vmin = float(np.percentile(pos_all, 5.0))

    slice_specs = [
        (merid_1, "A. Meridional Slice (q_x, q_∥, q_y=0)\nOblate Core + X-Facet Streaks + Layer Lines", "q_x (nm⁻¹)", "q_∥ along 5-fold axis (nm⁻¹)", True),
        (merid_2, "B. Orthogonal Meridional Slice (q_y, q_∥, q_x=0)\nConsistent Pyramidal Cone & Longitudinal Fringes", "q_y (nm⁻¹)", "q_∥ along 5-fold axis (nm⁻¹)", True),
        (equat,   "C. Equatorial Slice (q_x, q_y, q_∥=0)\nConcentric Cross-Sectional Rings (D ≈ 29.6 nm)", "q_x (nm⁻¹)", "q_y (nm⁻¹)", False),
    ]
    for k, (sl, ttl, xl, yl, annotate_cone) in enumerate(slice_specs):
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow(np.clip(sl, 0, None) ** 0.20, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
        if annotate_cone:
            # Overlay dashed guide lines for pyramidal facet normal angle alpha = arctan(D / L) ~ 20.5 deg!
            alpha_rad = np.arctan(29.6 / 79.3)
            qq = np.linspace(0.022, 0.11, 50)
            for sx in [-1, 1]:
                for sy in [-1, 1]:
                    ax.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=1.0, alpha=0.7)
            ax.text(-0.134, 0.122, "Pyramidal facet normal (±20.5°)", color="#4cc9f0", fontsize=8.0, fontweight="bold", ha="left")
        ax.set_xlim(-0.142, 0.142)
        ax.set_ylim(-0.142, 0.142)
        ax.set_xlabel(xl, fontsize=9.5)
        ax.set_ylabel(yl, fontsize=9.5)
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02, label="I(q)^0.2")

    # Bottom Row: 3D Reciprocal-Space Isosurfaces (Oblique, Cutaway, and Real-Space + Theoretical Reference)
    ax_3d1 = fig.add_subplot(gs[1, 0], projection="3d")
    _render_shaded_isosurface(
        ax_3d1,
        canon_d,
        coord_scale,
        elev=25.0,
        azim=38.0,
        title="D. 3D Reciprocal Intensity Isosurfaces\n(1.1-vox sub-speckle regularized; 0.42/0.56/0.74 I^0.2)",
        cut_octant=False,
    )

    ax_3d2 = fig.add_subplot(gs[1, 1], projection="3d")
    _render_shaded_isosurface(
        ax_3d2,
        canon_d,
        coord_scale,
        elev=14.0,
        azim=-75.0,
        title="E. 3D Meridional Half-Cutaway View\nOblate Core + 2nd Equatorial Ring + X-Facet Cones",
        cut_octant=True,
    )

    # Panel F: Real-space canonical Au pentagonal bipyramid + Polydisperse Theoretical Meridional Reference
    sub_f = gs[1, 2].subgridspec(1, 2, wspace=0.12)
    ax_real = fig.add_subplot(sub_f[0, 0], projection="3d")
    bp_ref = FiveFoldBipyramid(
        length=nm_to_model_length(79.3),
        diameter=nm_to_model_length(29.6),
        tip_diameter=nm_to_model_length(8.0),
        density=1.0,
    )
    verts, face_ids = bp_ref.vertices_and_faces()
    verts_nm = verts * (0.20664032 * 8500.0)
    # Map model y (long axis) -> vertical z for visual alignment with Panels A-E!
    verts_plot = np.column_stack([verts_nm[:, 0], verts_nm[:, 2], verts_nm[:, 1]])
    faces_3d = [verts_plot[list(f)] for f in face_ids]
    poly_bp = Poly3DCollection(faces_3d, facecolor="#e9c46a", edgecolor="#5c4000", alpha=0.90, linewidth=0.9)
    ax_real.add_collection3d(poly_bp)
    ax_real.set_xlim(-45, 45)
    ax_real.set_ylim(-45, 45)
    ax_real.set_zlim(-45, 45)
    ax_real.set_box_aspect((1, 1, 1))
    ax_real.view_init(elev=18, azim=35)
    ax_real.set_xlabel("x (nm)", fontsize=8, labelpad=-3)
    ax_real.set_ylabel("y (nm)", fontsize=8, labelpad=-3)
    ax_real.set_zlabel("z (nm)", fontsize=8, labelpad=-3)
    ax_real.tick_params(labelsize=7)
    ax_real.set_title("F1. Real-Space Object\nAu Bipyramid (~79×30 nm)", fontsize=9.2, fontweight="bold")

    ax_th = fig.add_subplot(sub_f[0, 1])
    rr_px = np.hypot(*np.meshgrid(
        (np.arange(n) - c) / coord_scale, (np.arange(n) - c) / coord_scale, indexing="ij"
    ))
    th_msk = np.where((rr_px >= 31.0) & (rr_px <= 250.0), theo_merid1.T, 0.0)
    tpos = th_msk[th_msk > 0] ** 0.20
    ax_th.imshow(
        np.clip(th_msk, 0, None) ** 0.20,
        origin="lower",
        cmap="inferno",
        vmin=float(np.percentile(tpos, 5.0)),
        vmax=float(np.percentile(tpos, 99.7)),
        extent=ext,
    )
    ax_th.set_xlim(-0.142, 0.142)
    ax_th.set_ylim(-0.142, 0.142)
    ax_th.set_xlabel("q_x (nm⁻¹)", fontsize=8.5)
    ax_th.set_ylabel("q_∥ (nm⁻¹)", fontsize=8.5)
    ax_th.tick_params(labelsize=7.5)
    ax_th.set_title("F2. Polydisperse Model\nEnsemble |F(q)|² Slice", fontsize=9.2, fontweight="bold")

    fig.suptitle(
        "Reconstructed 3D Diffraction Intensity Volume of Ground-State Au Pentagonal Bipyramids (NeoEMC, N=1,000)",
        fontsize=13.5,
        fontweight="bold",
    )
    out = analysis_dir / "fig4_3d_reciprocal_space_visualization.png"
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

    inten_d, weight_d, attrs_d = load_recon(neo_root / "sz16_representative_stratified_1000/reconstruction.h5")
    inten_h1, _, _ = load_recon(neo_root / "sz16_representative_half1_500/reconstruction.h5")
    inten_h2, _, _ = load_recon(neo_root / "sz16_representative_half2_500/reconstruction.h5")
    inten_c, _, _ = load_recon(neo_root / "sz16_clean_unstratified_1916/reconstruction.h5")
    inten_b, _, _ = load_recon(neo_root / "sz16_control_brightest_1000/reconstruction.h5")
    inten_a, _, attrs_a = load_recon(
        neo_root / "pattern_14354_bin4_3d_fluence_beta00001_q4to11_grid255_i80/reconstruction.h5"
    )

    coord_scale = float(attrs_d["coordinate_scale"])

    print("Aligning 3D reconstructions to canonical principal axes...")
    rot_d = principal_long_axis_rotation(inten_d)
    canon_d = rotate_volume(inten_d, rot_d, order=3)
    canon_w = rotate_volume(weight_d, rot_d, order=1)

    canon_c = rotate_volume(inten_c, principal_long_axis_rotation(inten_c), order=3)
    canon_b = rotate_volume(inten_b, principal_long_axis_rotation(inten_b), order=3)
    canon_a = rotate_volume(inten_a, principal_long_axis_rotation(inten_a), order=3)

    h1_canon = rotate_volume(inten_h1, principal_long_axis_rotation(inten_h1), order=3)
    h2_canon = rotate_volume(inten_h2, principal_long_axis_rotation(inten_h2), order=3)

    print("Registering Split-Half 2 onto Split-Half 1 (SO(3) rigid alignment on inner shell)...")
    h2_aligned, align_cc = align_half2_to_half1(h1_canon, h2_canon)
    print(f"Split-half inner-shell alignment anisotropic CC = {align_cc:.4f}")

    # Save principal-axis-aligned canonical 3D intensity volume alongside raw reconstruction.h5!
    aligned_h5 = neo_root / "sz16_representative_stratified_1000/reconstruction_canonical_aligned.h5"
    with h5py.File(aligned_h5, "w") as fh:
        fh.create_dataset("intensity", data=canon_d.astype("f4"), compression="gzip", compression_opts=1)
        fh.create_dataset("weight", data=canon_w.astype("f4"), compression="gzip", compression_opts=1)
        fh.create_dataset("principal_rotation_matrix", data=rot_d.astype("f8"))
        for k, v in attrs_d.items():
            fh.attrs[k] = v
        fh.attrs["canonical_axes"] = "(q_perp1, q_parallel_long_axis, q_perp2)"

    fsc_df = compute_shell_correlations(h1_canon, h2_aligned, coord_scale)
    fsc_df.write_csv(args.analysis_dir / "split_half_fsc_metrics.csv")
    print("\n=== SPLIT-HALF 3D CORRELATION METRICS ===")
    with pl.Config(tbl_rows=40, tbl_cols=12, tbl_width_chars=140):
        print(fsc_df)

    print("\nComputing polydisperse analytical bipyramid ensemble slices...")
    strat_d_meta = pl.read_parquet(args.analysis_dir / "sz16_representative_stratified_1000.parquet")
    theo_merid1, theo_equat, _ = compute_ensemble_analytical_slices(strat_d_meta, canon_d.shape[0], coord_scale)

    f3 = make_fig3_convergence_validation(
        cfg, args.analysis_dir, canon_d, canon_c, canon_b, canon_a, fsc_df, theo_merid1, coord_scale
    )
    print(f"Wrote {f3}")

    f4 = make_fig4_3d_visualization(canon_d, theo_merid1, theo_equat, coord_scale, args.analysis_dir)
    print(f"Wrote {f4}")

    # Save concise JSON quantitative summary of findings
    summary_metrics = {
        "chosen_dataset": "sz16_representative_stratified_1000",
        "num_frames": 1000,
        "num_runs": int(strat_d_meta["run"].n_unique()),
        "coordinate_scale_vox_per_native_px": round(coord_scale, 6),
        "split_half_inner_aniso_cc": round(align_cc, 4),
        "fsc_half_min": round(float(fsc_df["fsc_half"].min()), 4),
        "fsc_half_median": round(float(fsc_df["fsc_half"].median()), 4),
        "cc_aniso_half_low_q_mean_r18_55": round(
            float(fsc_df.filter(pl.col("r_vox") <= 55)["cc_aniso_half"].mean()), 4
        ),
        "cc_aniso_half_high_q_out_of_sample_mean_r55_100": round(
            float(fsc_df.filter(pl.col("r_vox").is_between(55, 100))["cc_aniso_half"].mean()), 4
        ),
        "canonical_volume_h5": str(aligned_h5),
    }
    (args.analysis_dir / "validation_summary.json").write_text(json.dumps(summary_metrics, indent=2), encoding="utf-8")
    print("Saved validation_summary.json:", summary_metrics)


if __name__ == "__main__":
    main()
