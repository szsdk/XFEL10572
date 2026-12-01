"""Generate publication-grade dataset exploration, strategy comparison, and gallery figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import emcfile as ef
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import polars as pl

from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.db import open_databases


def make_fig1_selection(cfg, analysis_dir: Path) -> Path:
    _, _, bin4_db = open_databases(cfg)
    det4 = ef.detector(cfg.reconstruction_detector_file)
    good4 = det4.mask == ef.PixelType.GOOD
    r4 = np.linalg.norm(det4.coor, axis=1)

    cat = pl.read_parquet(analysis_dir / "catalog_51633_characterized.parquet")
    unp = cat.filter(pl.col("is_unpumped"))
    strat_b = pl.read_parquet(analysis_dir / "sz16_control_brightest_1000.parquet")
    strat_c = pl.read_parquet(analysis_dir / "sz16_clean_unstratified_1916.parquet")
    strat_d = pl.read_parquet(analysis_dir / "sz16_representative_stratified_1000.parquet")

    # Radial SNR profile: Strategy D vs non-51k carrier-gas background frames
    pats_d = bin4_db.query(strat_d.select("frame_id"))
    mean_d = np.asarray((pats_d._get_sparse_ones() + pats_d._get_sparse_multi()).mean(axis=0)).ravel()

    unp_all = pl.read_parquet(
        cfg.reconstruction_dir
        / "clcc_emc2d_cumulative/selections/au_bipyramids_30_100_unpumped_full_det_v3_bin4_r40_400_p8000_g5_array.parquet"
    )
    bg_sample = unp_all.join(cat.select("frame_id"), on="frame_id", how="anti").sample(n=1500, seed=2026)
    pats_bg = bin4_db.query(bg_sample.select("frame_id"))
    mean_bg = np.asarray((pats_bg._get_sparse_ones() + pats_bg._get_sparse_multi()).mean(axis=0)).ravel()

    rbins = np.linspace(31.0, 460.0, 44)
    rc, sig_r, bg_r = [], [], []
    for a, b in zip(rbins[:-1], rbins[1:]):
        m = good4 & (r4 >= a) & (r4 < b)
        if m.sum() > 5:
            rc.append(0.5 * (a + b))
            sig_r.append(float(mean_d[m].mean()))
            bg_r.append(float(mean_bg[m].mean()))
    rc = np.asarray(rc)
    sig_r = np.asarray(sig_r)
    bg_r = np.asarray(bg_r)

    fig = plt.figure(figsize=(15.5, 11.5), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig)

    # Panel A: Radial Signal vs Background & Cutoff Physics
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.semilogy(rc, sig_r, color="#d95f02", lw=2.3, label="Selected bipyramids (Strategy D, N=1,000)")
    ax_a.semilogy(rc, bg_r, color="#525252", lw=1.9, ls="--", label="Empty/carrier-gas REDU triggers (N=1,500)")
    ax_a.axvspan(31, 80, color="#1b9e77", alpha=0.14, label="r=[31, 80): 21–23× SNR core (lost in r80_400!)")
    ax_a.axvspan(250, 460, color="#7570b3", alpha=0.11, label="r>250: background floor (SNR < 0.4×, excluded)")
    ax_a.axvline(250, color="#1b9e77", lw=1.6, ls=":")
    ax_a.set_xlim(31, 450)
    ax_a.set_xlabel("Detector radius r (native 200 µm pixels; q = r / [8500 λ])", fontsize=10)
    ax_a.set_ylabel("Mean intensity (photons / bin4 pixel / frame)", fontsize=10)
    ax_a.set_title("A. Radial Signal-to-Background Profile & Reconstruction Window", fontsize=11, fontweight="bold")
    ax_a.legend(fontsize=8.3, loc="upper right", frameon=True)
    ax_a.grid(alpha=0.25, which="both")

    # Panel B: Intensity-Score Bias Elimination (r = 0.911)
    ax_b = fig.add_subplot(gs[0, 1])
    u_ph = np.maximum(unp["ph_r31_250"].to_numpy(), 10.0)
    u_sc = unp["score5"].to_numpy()
    hb = ax_b.hexbin(np.log10(u_ph), u_sc, gridsize=55, bins="log", mincnt=1, cmap="Greys", alpha=0.75)
    fig.colorbar(hb, ax=ax_b, label="Unpumped 32k frames (log count)", pad=0.01)
    ax_b.scatter(
        np.log10(strat_d["ph_r31_250"].to_numpy()),
        strat_d["score5"].to_numpy(),
        s=10,
        c="#1b9e77",
        alpha=0.65,
        label="Strategy D selected (N=1,000, debiased)",
    )
    ax_b.axhline(-8.2, color="#e41a1c", ls="--", lw=1.5, label="Naive fixed score ≥ -8.2 cut (biases to bright hits)")
    ax_b.axvline(np.log10(580), color="#2b8cbe", ls=":", lw=1.4)
    ax_b.axvline(np.log10(18000), color="#2b8cbe", ls=":", lw=1.4, label="Single-particle window [580, 18k] ph")
    ax_b.set_xlim(2.3, 6.2)
    ax_b.set_ylim(-10.8, -5.0)
    ax_b.set_xlabel("log10(Good-pixel photons in r=[31, 250])", fontsize=10)
    ax_b.set_ylabel("MCMC FiveFold Poisson score", fontsize=10)
    ax_b.set_title("B. Eliminating Score-Brightness Selection Bias (r = 0.911)", fontsize=11, fontweight="bold")
    ax_b.legend(fontsize=8.3, loc="lower right", frameon=True)
    ax_b.grid(alpha=0.25)

    # Panel C: Morphological Homogeneity & V^2 Brightness Bias
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.hexbin(
        unp["diameter_nm"].to_numpy(),
        unp["length_nm"].to_numpy(),
        gridsize=45,
        bins="log",
        mincnt=1,
        cmap="Blues",
        alpha=0.55,
    )
    ax_c.scatter(
        strat_b["diameter_nm"].to_numpy(),
        strat_b["length_nm"].to_numpy(),
        s=13,
        facecolors="none",
        edgecolors="#e41a1c",
        alpha=0.55,
        lw=0.8,
        label="Strategy B: Top-1,000 brightest (46.8% D>38nm spheres!)",
    )
    ax_c.scatter(
        strat_d["diameter_nm"].to_numpy(),
        strat_d["length_nm"].to_numpy(),
        s=12,
        c="#d95f02",
        alpha=0.75,
        label="Strategy D: Stratified representative (D=29.6±1.8 nm)",
    )
    ax_c.axvspan(38.0, 45.5, color="#e41a1c", alpha=0.09, label="Spherical byproduct pileup (D → 45 nm)")
    ax_c.set_xlim(19.5, 45.8)
    ax_c.set_ylim(68.5, 131.5)
    ax_c.set_xlabel("Fitted equatorial diameter D (nm)", fontsize=10)
    ax_c.set_ylabel("Fitted bipyramid length L (nm)", fontsize=10)
    ax_c.set_title("C. Particle Size Distribution & V² Sphere-Contaminant Rejection", fontsize=11, fontweight="bold")
    ax_c.legend(fontsize=8.2, loc="upper left", frameon=True)
    ax_c.grid(alpha=0.25)

    # Panel D: Polar Orientation Coverage cos(theta_z)
    ax_d = fig.add_subplot(gs[1, 1])
    bins_cz = np.linspace(0.0, 1.0, 6)
    centers = 0.5 * (bins_cz[:-1] + bins_cz[1:])
    w = 0.041

    p14 = pl.read_parquet(
        cfg.reconstruction_dir
        / "clcc_emc2d_cumulative/au_bipyramids_30_100_full_det_v3_bin4_r40_400_p8000_g5_array/pattern_14354.parquet"
    )
    s14 = cat.filter(pl.col("frame_id").is_in(p14["hit_id"].implode()))

    for offset, sub_df, lbl, col in [
        (-1.5 * w, s14, "Strategy A: CLCC 14,354 (16.9× polar bias)", "#969696"),
        (-0.5 * w, strat_b, "Strategy B: Top-1,000 brightest (58.5× bias)", "#e41a1c"),
        (+0.5 * w, strat_c, "Strategy C: Clean unstratified (4.4× bias)", "#377eb8"),
        (+1.5 * w, strat_d, "Strategy D: Chosen stratified (1.00× uniform!)", "#1b9e77"),
    ]:
        h = np.histogram(sub_df["cos_theta_z"].to_numpy(), bins=bins_cz)[0].astype(float)
        h /= h.sum()
        ax_d.bar(centers + offset, h, width=w, color=col, alpha=0.88, label=lbl, edgecolor="black", linewidth=0.4)

    ax_d.axhline(0.20, color="black", ls="--", lw=1.4, label="Ideal isotropic 3D orientation (0.20 / quintile)")
    ax_d.set_xticks(centers, ["[0.0, 0.2)\nside-on", "[0.2, 0.4)", "[0.4, 0.6)\ntilted", "[0.6, 0.8)", "[0.8, 1.0]\nend-on"])
    ax_d.set_ylim(0, 0.85)
    ax_d.set_xlabel("Polar tilt quintile |cos θ_z| = |u_long · z_beam|", fontsize=10)
    ax_d.set_ylabel("Fraction of selected dataset", fontsize=10)
    ax_d.set_title("D. 3D Orientation Coverage Across Selection Strategies", fontsize=11, fontweight="bold")
    ax_d.legend(fontsize=8.1, loc="upper left", frameon=True)
    ax_d.grid(alpha=0.25, axis="y")

    fig.suptitle(
        "Au Pentagonal Bipyramids (p010572): Physics-Guided Dataset Selection & Strategy Comparison",
        fontsize=13.5,
        fontweight="bold",
    )
    out = analysis_dir / "fig1_dataset_selection_and_strategies.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_fig2_gallery(cfg, analysis_dir: Path) -> Path:
    from scipy.ndimage import gaussian_filter

    _, bin1_db, _ = open_databases(cfg)
    det1 = ef.detector(cfg.detector_file)
    det1.detd = det1.ewald_rad
    ren1 = ef.det_render(det1)

    strat_d = pl.read_parquet(analysis_dir / "sz16_representative_stratified_1000.parquet")
    tiers = [
        ("Moderate single-hit\n(650–1,050 ph)", 650, 1050),
        ("Medium fluence\n(1,300–2,600 ph)", 1300, 2600),
        ("Strong focus hit\n(4,500–13,000 ph)", 4500, 13000),
    ]
    cz_labels = [
        "Side-on\n|cos θz| ∈ [0, 0.2)",
        "Low tilt\n|cos θz| ∈ [0.2, 0.4)",
        "Mid tilt\n|cos θz| ∈ [0.4, 0.6)",
        "High tilt\n|cos θz| ∈ [0.6, 0.8)",
        "Near end-on\n|cos θz| ∈ [0.8, 1.0]",
    ]

    fig, axes = plt.subplots(3, 5, figsize=(16.5, 10.4), constrained_layout=True)
    for r_i, (tier_lbl, pmin, pmax) in enumerate(tiers):
        for c_i in range(5):
            cand = strat_d.filter(
                (pl.col("cz_bin") == c_i)
                & pl.col("ph_r31_250").is_between(pmin, pmax)
                & (pl.col("friedel_cc") >= 0.94)
            ).sort("score_resid_debiased", descending=True)
            if cand.is_empty():
                cand = strat_d.filter(pl.col("cz_bin") == c_i).sort(
                    (pl.col("ph_r31_250") - 0.5 * (pmin + pmax)).abs()
                )
            row = cand.row(0, named=True)
            pat = np.asarray(
                bin1_db.query(pl.DataFrame({"frame_id": [row["frame_id"]]}, schema={"frame_id": pl.UInt64}))[0]
            ).reshape(-1).astype(np.float32)
            rendered = ren1.render(pat)
            valid_mask = np.isfinite(rendered) & ~np.ma.getmaskarray(rendered)
            raw_canvas = np.where(valid_mask, np.clip(np.asarray(rendered, dtype=np.float32), 0.0, None), 0.0)
            # Gentle 1.2-px display kernel (~0.3x bin4 pixel) makes sparse single-photon hits legible at print scale
            smooth = gaussian_filter(raw_canvas, sigma=1.2)
            w_mask = gaussian_filter(valid_mask.astype(np.float32), sigma=1.2)
            disp = np.where(valid_mask, (smooth / np.maximum(w_mask, 1e-4)) ** 0.30, np.nan)
            pos = disp[np.isfinite(disp) & (disp > 0)]
            vmax = float(np.percentile(pos, 99.6)) if len(pos) else 1.0

            ax = axes[r_i, c_i]
            cmap = plt.get_cmap("inferno").copy()
            cmap.set_bad("#2a2a2a")
            ax.imshow(disp, origin="lower", cmap=cmap, vmin=0, vmax=max(vmax, 0.25), extent=ren1.frame_extent())
            ax.set_xlim(-210, 210)
            ax.set_ylim(-210, 210)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"r{row['run']:04d} | ph={row['ph_r31_250']:.0f} | SBR={row['sbr']:.0f}\n"
                f"θz={row['theta_z_deg']:.0f}° | D={row['diameter_nm']:.1f}, L={row['length_nm']:.0f} nm",
                fontsize=8.3,
            )
            if r_i == 0:
                ax.annotate(
                    cz_labels[c_i],
                    xy=(0.5, 1.24),
                    xycoords="axes fraction",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                    fontweight="bold",
                )
            if c_i == 0:
                ax.set_ylabel(tier_lbl, fontsize=9.5, fontweight="bold")

    fig.suptitle(
        "Chosen Representative Subset (Strategy D, N=1,000): Experimental Patterns Across 3D Orientations & Fluence Tiers",
        fontsize=13,
        fontweight="bold",
    )
    out = analysis_dir / "fig2_representative_diffraction_gallery.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--analysis-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    f1 = make_fig1_selection(cfg, args.analysis_dir)
    print(f"Wrote {f1}")
    f2 = make_fig2_gallery(cfg, args.analysis_dir)
    print(f"Wrote {f2}")


if __name__ == "__main__":
    main()
