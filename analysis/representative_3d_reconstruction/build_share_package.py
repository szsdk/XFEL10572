"""Assemble a clean, self-contained shareable package of the ID5 3D reconstruction for colleagues."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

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


WAVELENGTH_NM = 0.20664032  # 6.0 keV
EWALD_RAD_BIN4_PX = 8500.0


def export_self_documented_h5(src_h5: Path, dst_h5: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Copy the ID5 reconstruction HDF5 and add calibrated 1D q coordinate axes + clear metadata."""
    shutil.copy2(src_h5, dst_h5)
    dst_h5.chmod(0o644)
    with h5py.File(dst_h5, "r+") as fh:
        inten = fh["intensity"][:].astype(np.float32)
        coord_scale = float(fh.attrs["coordinate_scale"])
        n = inten.shape[0]
        c = 0.5 * (n - 1.0)
        vox_idx = np.arange(n, dtype=np.float64) - c
        # Crystallographic spatial frequency q = 1/d (nm^-1) and physics wavevector Q = 2*pi/d (nm^-1)
        q_1_over_d = ((vox_idx / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)).astype(np.float32)
        q_2pi_over_d = (2.0 * np.pi * q_1_over_d).astype(np.float32)

        for name in ("q_1_over_d_nm_inv", "q_2pi_over_d_nm_inv"):
            if name in fh:
                del fh[name]
        ds_q = fh.create_dataset("q_1_over_d_nm_inv", data=q_1_over_d)
        ds_q.attrs["description"] = "1D voxel coordinates in crystallographic spatial frequency q = 1/d (nm^-1) along axes 0, 1, 2"
        ds_Q = fh.create_dataset("q_2pi_over_d_nm_inv", data=q_2pi_over_d)
        ds_Q.attrs["description"] = "1D voxel coordinates in scattering wavevector Q = 2*pi/d = 4*pi*sin(theta)/lambda (nm^-1)"

        fh.attrs["sample"] = "Au pentagonal bipyramids 30-100 (unpumped ground state, EuXFEL SPB/SFX p010572)"
        fh.attrs["photon_energy_keV"] = 6.0
        fh.attrs["wavelength_nm"] = WAVELENGTH_NM
        fh.attrs["ewald_radius_bin4_px"] = EWALD_RAD_BIN4_PX
        fh.attrs["axis_convention"] = (
            "intensity has shape (255, 255, 255) corresponding to (q_x, q_y, q_parallel). "
            "Array axis 2 (q_parallel) is the 5-fold bipyramid long axis; axes 0 and 1 span the equatorial plane."
        )
        fh.attrs["symmetry_enforced"] = "Two-stage IA (20 burn-in iters) -> ID5 (40 iters; 20-fold D5 dihedral + Friedel inversion)"
        fh.attrs["split_half_validation"] = (
            "Independent 500 vs 500 split-half CC_aniso,1/2 = 0.983 (d=51..17 nm), "
            "0.823 out-of-sample (d=16.2..8.5 nm), and CC* = 0.609 at detector window edge d = 7.28 nm."
        )
    return inten, q_1_over_d, coord_scale


def export_selection_tables(
    strat_meta_parquet: Path,
    recon_h5: Path,
    share_dir: Path,
) -> pl.DataFrame:
    """Export clean, self-contained CSV and Parquet frame selection lists with XFEL IDs and fit metadata."""
    df = pl.read_parquet(strat_meta_parquet)
    with h5py.File(recon_h5, "r") as fh:
        h5_fids = fh["frame_id"][:]
        fl_init = fh["fluence_initial"][:]
        fl_final = fh["fluence_final"][:]

    fl_df = pl.DataFrame({
        "frame_id": pl.Series(h5_fids, dtype=pl.UInt64),
        "fluence_initial": pl.Series(fl_init, dtype=pl.Float64).round(5),
        "fluence_final": pl.Series(fl_final, dtype=pl.Float64).round(5),
    })

    # Maintain exact frame order stored in reconstruction.h5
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
            "fluence_final",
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

    csv_path = share_dir / "selected_1000_frames.csv"
    pq_path = share_dir / "selected_1000_frames.parquet"
    merged.write_csv(csv_path)
    # Also include hit_id alias in parquet so existing spb_pipeline / run_neoemc_3d scripts accept it directly
    merged.with_columns(hit_id=pl.col("frame_id"), fluence_scale=pl.col("fluence_final")).write_parquet(pq_path)
    return merged


def render_2d_slices(
    vol_z: np.ndarray,
    q_axis: np.ndarray,
    fsc_comp_csv: Path,
    share_dir: Path,
) -> Path:
    """Render both a 4-panel overview figure and standalone high-resolution 2D slice PNGs."""
    slices_dir = share_dir / "slices_2d"
    slices_dir.mkdir(parents=True, exist_ok=True)

    n = vol_z.shape[0]
    c = n // 2
    c_vec = np.full(3, 0.5 * (n - 1.0))
    rm18 = Rotation.from_euler("z", 18.0, degrees=True).as_matrix()
    vol_rot18 = affine_transform(vol_z, rm18, offset=c_vec - rm18 @ c_vec, order=1, mode="constant", cval=0.0)

    # 1. Meridional slice at phi = 0 deg (contains C2 axis; q_x horizontal, q_parallel vertical)
    merid_0 = vol_z[:, c, :].T
    # 2. Meridional slice at phi = 18 deg (bisector between C2 axes; q_perp,18 horizontal, q_parallel vertical)
    merid_18 = vol_rot18[:, c, :].T
    # 3. Equatorial slice at q_parallel = 0 (perpendicular to 5-fold axis)
    equat_0 = vol_z[:, :, c].T
    # 4. Off-equatorial slice through the first subsidiary biconical / layer-line ring (q_parallel = +0.022 nm^-1)
    dz_vox = int(round(0.022 / float(q_axis[1] - q_axis[0])))
    q_off_val = float(q_axis[c + dz_vox])
    off_equat = vol_z[:, :, c + dz_vox].T

    pos_all = vol_z[vol_z > 0] ** 0.20
    vmax = float(np.percentile(pos_all, 99.7))
    vmin = float(np.percentile(pos_all, 3.0))
    ext = [float(q_axis[0]), float(q_axis[-1]), float(q_axis[0]), float(q_axis[-1])]
    lim = 0.140

    individual_specs = [
        (
            "slice1_meridional_phi00deg.png",
            merid_0,
            "Meridional Slice (φ = 0°, Unsmoothed ID5, N=1,000)\nOblate Core, Longitudinal Layer Lines & ±20.5° Facet X-Arms",
            "q_x (nm⁻¹, q = 1/d)",
            "q_∥ along 5-fold axis (nm⁻¹)",
            True,
        ),
        (
            "slice2_meridional_phi18deg.png",
            merid_18,
            "Meridional Bisector Slice (φ = 18°, Unsmoothed ID5, N=1,000)\nMidway Between Dihedral Axes — Biconical Facet Streaks",
            "q_⊥,18° (nm⁻¹, q = 1/d)",
            "q_∥ along 5-fold axis (nm⁻¹)",
            True,
        ),
        (
            "slice3_equatorial_qpar0.png",
            equat_0,
            "Equatorial Central Slice (q_∥ = 0, Unsmoothed ID5, N=1,000)\nPerpendicular to 5-Fold Axis — Concentric Subsidiary Rings",
            "q_x (nm⁻¹, q = 1/d)",
            "q_y (nm⁻¹, q = 1/d)",
            False,
        ),
        (
            "slice4_off_equatorial_layer_qpar0p022.png",
            off_equat,
            f"Off-Equatorial Slice (q_∥ = +{q_off_val:.3f} nm⁻¹, Unsmoothed ID5)\nCross-Section Through Pyramidal Facet Cone & Subsidiary Lobe",
            "q_x (nm⁻¹, q = 1/d)",
            "q_y (nm⁻¹, q = 1/d)",
            False,
        ),
    ]

    alpha_rad = np.arctan(29.57 / 79.34)
    qq = np.linspace(0.022, 0.125, 60)

    for fname, sl, ttl, xl, yl, show_cone in individual_specs:
        fig_s, ax_s = plt.subplots(figsize=(6.6, 5.8), constrained_layout=True)
        im_s = ax_s.imshow(np.clip(sl, 0, None) ** 0.20, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
        if show_cone:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    ax_s.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=1.1, alpha=0.75)
            ax_s.text(-0.132, 0.122, "Pyramidal facet normal (±20.5°)", color="#4cc9f0", fontsize=8.5, fontweight="bold")
        ax_s.set_xlim(-lim, lim)
        ax_s.set_ylim(-lim, lim)
        ax_s.set_xlabel(xl, fontsize=10)
        ax_s.set_ylabel(yl, fontsize=10)
        ax_s.set_title(ttl, fontsize=10.5, fontweight="bold")
        fig_s.colorbar(im_s, ax=ax_s, shrink=0.84, pad=0.02, label="I(q)^0.2 (photon units^0.2)")
        fig_s.savefig(slices_dir / fname, dpi=180)
        plt.close(fig_s)

    # Also save exact 2D float32 arrays in a lightweight .npz for instant plotting
    np.savez_compressed(
        slices_dir / "slices_2d_float32.npz",
        q_1_over_d_nm_inv=q_axis,
        meridional_phi00deg=merid_0.astype(np.float32),
        meridional_phi18deg=merid_18.astype(np.float32),
        equatorial_qpar0=equat_0.astype(np.float32),
        off_equatorial_qpar0p022=off_equat.astype(np.float32),
    )

    # Build top-level 2x2 summary figure: 3 key orthogonal/off-axis 2D slices + 1D profiles & Split-Half FSC
    fsc_df = pl.read_csv(fsc_comp_csv)
    fig = plt.figure(figsize=(14.4, 12.2), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig)

    panel_slices = [
        (gs[0, 0], merid_0, "A. Meridional Slice (φ = 0°, Unsmoothed)\nOblate Core, Layer Lines & ±20.5° Pyramidal Facet X-Arms", "q_x (nm⁻¹)", "q_∥ along 5-fold axis (nm⁻¹)", True),
        (gs[0, 1], equat_0, "B. Equatorial Slice (q_∥ = 0, Unsmoothed)\nPlane Perpendicular to 5-Fold Symmetry Axis", "q_x (nm⁻¹)", "q_y (nm⁻¹)", False),
        (gs[1, 0], off_equat, f"C. Off-Equatorial Slice (q_∥ = +{q_off_val:.3f} nm⁻¹)\nCross-Section Intersecting Pyramidal Facet Cone", "q_x (nm⁻¹)", "q_y (nm⁻¹)", False),
    ]
    for sub, sl, ttl, xl, yl, show_cone in panel_slices:
        ax = fig.add_subplot(sub)
        im = ax.imshow(np.clip(sl, 0, None) ** 0.20, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
        if show_cone:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    ax.plot(sx * qq * np.cos(alpha_rad), sy * qq * np.sin(alpha_rad), "--", color="#4cc9f0", lw=1.1, alpha=0.75)
            ax.text(-0.132, 0.122, "Pyramidal facet normal (±20.5°)", color="#4cc9f0", fontsize=8.5, fontweight="bold")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(xl, fontsize=10)
        ax.set_ylabel(yl, fontsize=10)
        ax.set_title(ttl, fontsize=10.8, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.84, pad=0.02, label="I(q)^0.2")

    # Panel D: Equatorial & Longitudinal 1D Intensity + Independent Split-Half Validation Curve
    ax_d = fig.add_subplot(gs[1, 1])
    r_idx = np.arange(17, 122)
    q_prof = q_axis[c + r_idx]
    merid_avg = 0.5 * (vol_z[:, c, :] + vol_z[c, :, :])  # (perp, parallel)
    eq_1d = 0.5 * (merid_avg[c + r_idx, c - 2 : c + 3].mean(axis=1) + merid_avg[c - r_idx, c - 2 : c + 3].mean(axis=1))
    par_1d = 0.5 * (merid_avg[c - 2 : c + 3, c + r_idx].mean(axis=0) + merid_avg[c - 2 : c + 3, c - r_idx].mean(axis=0))

    ax_d.semilogy(q_prof, eq_1d, "-", lw=2.3, color="#d95f02", label="Equatorial profile I(q_⊥, q_∥=0)")
    ax_d.semilogy(q_prof, par_1d, "-", lw=2.3, color="#1b9e77", label="Longitudinal profile I(q_⊥=0, q_∥)")
    ax_d.set_xlabel("Spatial frequency q = 1/d (nm⁻¹)", fontsize=10)
    ax_d.set_ylabel("Reconstructed Intensity (photon units, log scale)", fontsize=10)
    ax_d.grid(alpha=0.25, which="both")

    ax_d2 = ax_d.twinx()
    ax_d2.plot(
        fsc_df["q_nm_inv"].to_numpy(),
        fsc_df["id5_cc_half"].to_numpy(),
        "o--",
        ms=3.8,
        lw=1.7,
        color="#377eb8",
        label="Split-Half CC_aniso,1/2(q) (500 vs 500)",
    )
    ax_d2.plot(
        fsc_df["q_nm_inv"].to_numpy(),
        fsc_df["id5_cc_star"].to_numpy(),
        "-",
        lw=2.0,
        color="#7570b3",
        label="Full-Dataset CC*(q) (>0.60 to d=7.3 nm!)",
    )
    ax_d2.set_ylim(0.0, 1.05)
    ax_d2.set_ylabel("Split-Half Anisotropic Reproducibility (CC)", fontsize=10, color="#377eb8")
    ax_d2.tick_params(axis="y", labelcolor="#377eb8")

    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, fontsize=8.3, loc="lower left", frameon=True)
    ax_d.set_title("D. Principal 1D Profiles & Split-Half Validation (ID5, N=1,000)", fontsize=10.8, fontweight="bold")

    fig.suptitle(
        "3D Diffraction Intensity Reconstruction of Au Pentagonal Bipyramids (NeoEMC IA→ID5, N=1,000 Unpumped Hits)",
        fontsize=13.2,
        fontweight="bold",
    )
    overview_path = share_dir / "2d_slices_overview.png"
    fig.savefig(overview_path, dpi=180)
    plt.close(fig)
    return overview_path


def write_docs_and_email(share_dir: Path, fsc_comp_csv: Path) -> None:
    shutil.copy2(fsc_comp_csv, share_dir / "split_half_fsc_validation.csv")

    readme_text = """# Au Pentagonal Bipyramid 3D Diffraction Intensity Reconstruction (`IA → ID5`, N=1,000)

Self-contained package for the 3D single-particle X-ray diffraction intensity reconstruction of ground-state (unpumped) gold pentagonal bipyramids (`Au bipyramids 30-100`, median diameter $D = 29.6\\text{ nm}$, length $L = 79.3\\text{ nm}$) from European XFEL SPB/SFX beamtime `p010572` ($6.0\\text{ keV}$, $\\lambda = 0.20664\\text{ nm}$, `AGIPD1M` $4\\times 4$-binned geometry `det_260626_v3_bin4.h5`).

## Folder Contents

- `bipyramid_id5_3d_recon_N1000.h5` — Full-dataset (`N = 1,000`) 3D NeoEMC intensity reconstruction on a `255 × 255 × 255` reciprocal-space grid using two-stage `IA → ID5` refinement (20 unconstrained Friedel burn-in iterations followed by 40 iterations with 20-fold $D_5 + \\mathcal{I}$ pentagonal bipyramid symmetry).
- `selected_1000_frames.csv` & `selected_1000_frames.parquet` — The 1,000 selected single-particle frames with EuXFEL identifiers (`frame_id`, `run`, `emc_file`, `emc_id`, `train_id`, `pulse_id`), NeoEMC per-shot `fluence_final`, split-half assignment (`1` or `2`), photon/SBR/Friedel metrics, and 3D MCMC morphological/orientation parameters.
- `2d_slices_overview.png` — 4-panel summary of unsmoothed orthogonal/off-equatorial 2D slices plus principal 1D profiles and split-half $\\text{CC}_{1/2}(q)$ / $\\text{CC}^*(q)$ validation.
- `slices_2d/` — Standalone high-resolution 2D slice PNGs (`slice1_meridional_phi00deg.png`, `slice2_meridional_phi18deg.png`, `slice3_equatorial_qpar0.png`, `slice4_off_equatorial_layer_qpar0p022.png`) and float32 NumPy arrays (`slices_2d_float32.npz`).
- `split_half_fsc_validation.csv` — Shell-by-shell anisotropic split-half correlation comparing unconstrained `IA`, post-hoc symmetrized `IA`, and iterative `IA → ID5`.
- `EMAIL_TO_COLLEAGUE.md` — Ready-to-send concise introduction / email note explaining the dataset, reconstruction method, validation, and usage.

## Coordinate & Units Quick Reference

- **Array shape & axes:** `intensity` and `weight` have shape `(255, 255, 255)` ordered as `(q_x, q_y, q_parallel)`.
  - **Axis 2 (`intensity[:, :, k]`)** is parallel to the **5-fold bipyramid long axis** ($q_\\parallel$).
  - **Axes 0 and 1 (`intensity[:, :, 127]`)** span the **equatorial plane** ($q_x, q_y$) perpendicular to the 5-fold axis.
  - Geometric origin ($\\mathbf{q} = \\mathbf{0}$) is at voxel index `(127, 127, 127)`.
- **Reciprocal-space coordinates (stored directly inside the HDF5 file):**
  - `q_1_over_d_nm_inv`: crystallographic spatial frequency $q = 1/d = \\frac{2\\sin\\theta}{\\lambda}$ in $\\text{nm}^{-1}$ (voxel spacing $\\Delta q = 0.0011226\\text{ nm}^{-1}$; reconstructed annulus $q \\in [0.0176, 0.1426]\\text{ nm}^{-1}$, i.e. full-period $d \\in [56.8, 7.0]\\text{ nm}$).
  - `q_2pi_over_d_nm_inv`: physics scattering wavevector $Q = 2\\pi q = \\frac{4\\pi\\sin\\theta}{\\lambda}$ in $\\text{nm}^{-1}$.

## Minimal Python Loader (No Custom Dependencies Needed)

```python
import h5py
import numpy as np
import pandas as pd

with h5py.File("bipyramid_id5_3d_recon_N1000.h5", "r") as f:
    vol = f["intensity"][:]          # float32 (255, 255, 255): (q_x, q_y, q_parallel)
    weight = f["weight"][:]          # float32 (255, 255, 255): E+M symmetry-pooled weights
    q = f["q_1_over_d_nm_inv"][:]    # float32 (255,): q = 1/d in nm^-1 (center at index 127)

c = vol.shape[0] // 2                # 127
meridional_slice = vol[:, c, :].T    # (q_parallel, q_x) containing the 5-fold axis
equatorial_slice = vol[:, :, c].T    # (q_y, q_x) at q_parallel = 0

frames = pd.read_csv("selected_1000_frames.csv")
print(vol.shape, q[0], q[-1], len(frames))
```
"""
    (share_dir / "README.md").write_text(readme_text, encoding="utf-8")

    email_text = """Subject: 3D Diffraction Intensity Reconstruction of Au Pentagonal Bipyramids (EuXFEL p010572, ID5 N=1,000)

Hi [Name],

I am sharing a clean package with our representative 3D single-particle diffraction intensity reconstruction of the unpumped gold pentagonal bipyramids (`Au bipyramids 30-100`, 6.0 keV, EuXFEL SPB/SFX `p010572`), so you can inspect the 3D reciprocal-space volume directly or use it for downstream analysis / phase retrieval tests.

### What We Did Briefly
1. **Debiased 1,000-frame representative selection (`selected_1000_frames.csv`):**
   Earlier trial subsets were dominated by ultra-bright multi-particle aggregates, spherical byproducts ($D > 38\\text{ nm}$), and strong polar orientation pileup. Here we selected **1,000 clean, unpumped single-particle hits across 123 runs** (median `1,280` photons in $r \\in [31, 250]\\text{ px}$, median signal-to-background `21.4`, Friedel correlation `0.970`, median size $D = 29.6\\text{ nm} \\times L = 79.3\\text{ nm}$) stratified uniformly across polar tilt $|\\cos\\theta_z|$ and photon-count quartiles so the ensemble is not biased toward bright outliers.
2. **Two-stage five-fold symmetric 3D NeoEMC (`bipyramid_id5_3d_recon_N1000.h5`):**
   We ran 60 fluence-refined NeoEMC iterations on `r = [31, 250]` native pixels (`255³` grid): 20 unconstrained (`IA`, Friedel-only) burn-in iterations so the oblate core forms freely without fixed-axis trapping, followed by 40 iterations enforcing **20-fold `ID5` symmetry** ($D_5$ pentagonal dihedral + Friedel inversion, which remains valid even if particles have slight dihedral twist). Enforcing `ID5` *inside* the iterative M-step boosts empirical voxel SNR by **5.6×**, eliminates high-$q$ zero-photon pinholes, and sharpens E-step orientation posteriors — raising independent 500-vs-500 split-half anisotropic correlation (`CC_aniso,1/2`) from `0.28` (unconstrained) to **`0.82` across $d = 16.2 \\to 8.5\\text{ nm}$**, with full-dataset `CC* > 0.60` all the way to the **$d = 7.3\\text{ nm}$** ($3.6\\text{ nm}$ half-period) detector-window edge. (Note: while the meridional layer lines, subsidiary rings, and $\\pm 20.5^\\circ$ pyramidal facet X-cones are strongly resolved across split halves, fine 10-fold azimuthal ripples in the equatorial plane are still photon/polydispersity-limited at $N=1,000$, so avoid over-interpreting fine equatorial vertex petals.)

### What Is in the Folder
- **`bipyramid_id5_3d_recon_N1000.h5`** — The `255³` reconstructed 3D `intensity` and `weight` volumes (`float32`), plus calibrated 1D coordinate axes `q_1_over_d_nm_inv` ($q = 1/d$ in $\\text{nm}^{-1}$) and `q_2pi_over_d_nm_inv` ($Q = 2\\pi/d$ in $\\text{nm}^{-1}$). **Axis convention:** array axis `2` is the **5-fold bipyramid long axis** ($q_\\parallel$), axes `0, 1` span the equatorial plane ($q_x, q_y$), and voxel `(127, 127, 127)` is $\\mathbf{q} = \\mathbf{0}$.
- **`selected_1000_frames.csv` (and `.parquet`)** — All 1,000 frames in exact HDF5 order with `frame_id`, `run`, `emc_file`, `emc_id`, `train_id`, `pulse_id`, `split_half` (`1` or `2`), `fluence_final`, photon counts, and 3D fitted size/orientation metadata.
- **`2d_slices_overview.png` & `slices_2d/`** — Unsmoothed meridional ($\\phi = 0^\\circ$ and $18^\\circ$), equatorial ($q_\\parallel = 0$), and off-equatorial ($q_\\parallel = +0.022\\text{ nm}^{-1}$) slices, plus `slices_2d_float32.npz` and `split_half_fsc_validation.csv`.
- **`README.md`** — Includes a 6-line `h5py` + `pandas` snippet to load the 3D volume and slice it right away without any custom packages.

Let me know if you want the two 500-frame split-half volumes (`Half-1` / `Half-2`), the unconstrained `IA` baseline volume for comparison, or wider-$q$ reconstructions!

Best,
[Your Name]
"""
    (share_dir / "EMAIL_TO_COLLEAGUE.md").write_text(email_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parents[2]
    analysis_dir = Path(__file__).resolve().parent
    outputs_dir = analysis_dir / "outputs"
    share_dir = analysis_dir / "share_bipyramid_id5_3d_recon"
    share_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config((repo_dir / args.config).resolve() if not args.config.is_absolute() else args.config)
    src_h5 = cfg.reconstruction_dir / "neoemc_3d/sz16_rep1000_ia_to_id5/reconstruction.h5"
    dst_h5 = share_dir / "bipyramid_id5_3d_recon_N1000.h5"

    vol_z, q_axis, _ = export_self_documented_h5(src_h5, dst_h5)
    frames_df = export_selection_tables(
        outputs_dir / "sz16_representative_stratified_1000.parquet",
        dst_h5,
        share_dir,
    )
    overview_png = render_2d_slices(
        vol_z,
        q_axis,
        outputs_dir / "fsc_comparison_ia_vs_id5.csv",
        share_dir,
    )
    write_docs_and_email(share_dir, outputs_dir / "fsc_comparison_ia_vs_id5.csv")

    print(f"Shareable folder ready: {share_dir}")
    print(f"Exported {frames_df.height} frames across {frames_df['run'].n_unique()} runs")
    print(f"Overview figure: {overview_png}")


if __name__ == "__main__":
    main()
