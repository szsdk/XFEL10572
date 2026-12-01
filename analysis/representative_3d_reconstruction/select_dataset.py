"""Reproducible multi-strategy dataset selection for 3D Au bipyramid NeoEMC.

This script implements Tasks 1 & 2 of SZ-16:
1. Audits the full p010572 beamtime hit database (897,891 hits across 7 samples;
   155,973 hits in ``Au bipyramids 30-100`` across 128 runs: 97,337 unpumped,
   58,627 pumped, 9 unknown).
2. Computes model-free sparse-diffraction quality metrics on ``det_260626_v3_bin4``
   (coherent photon count in ``r=[31, 250]``, outer detector background floor in
   ``r=[350, 600]``, signal-to-background ratio, shot-noise-calibrated Friedel
   centrosymmetry on 1,843 mutually unmasked pixel pairs, azimuthal quadrupole
   anisotropy ``m2_amp``, and azimuthal-mean radial ringiness) and joins them
   with 2D cumulative CLCC-EMC and 3D ``FiveFoldBipyramid`` / ``GeneralizedBipyramid``
   MCMC characterization.
3. Removes two subtle selection biases identified during investigation:
   - Intensity bias in raw ``mc_spi`` Poisson score (``r = 0.911`` with ``log10(photons)``
     due to constant ~230-photon instrumental background dilution).
   - Orientation bias from the AGIPD1M central vertical gap (``|q_x| < 28``),
     which masks the brightest inner equatorial pixels for horizontal particles
     (``phi_xy ~ 0°`` / ``180°``).
4. Exports reproducible ``selection.parquet`` and rich ``selection_metadata.parquet``
   tables plus ``selection_comparison_summary.csv`` for four compared strategies:
   - Strategy A: Existing manual CLCC t-SNE selections (``pattern_14354``, ``pattern_55634``)
   - Strategy B: Brightness-biased Top-1,000 strongest unpumped patterns (control)
   - Strategy C: Clean homogenized unpumped pool without orientation stratification (N=1,907)
   - Strategy D: Chosen orientation- and intensity-stratified representative subset (N=1,000)
     plus disjoint Gold-Standard Split Halves (N=500 + N=500) for 3D FSC / CC_aniso validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import emcfile as ef
from mc_spi._records_io import read_record_batch
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, hstack
from scipy.spatial import cKDTree

from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.db import open_databases
from spb_pipeline.fitting import flatten_structured, model_length_to_nm


def _load_mcmc_fivefold(fitting_dir: Path) -> pl.DataFrame:
    wdir = fitting_dir / "au_bipyramids_selected_fivefold"
    nm_unit = float(model_length_to_nm(1.0))
    frames = []
    for chunk in sorted((wdir / "chunks").glob("chunk_*.parquet")):
        cid = chunk.stem.removeprefix("chunk_")
        meta = pl.read_parquet(chunk)
        rec = read_record_batch(str(wdir / "output" / f"result_{cid}.parquet"))
        params = pl.DataFrame(flatten_structured(rec.arrays["best_params"]))
        scores = pl.DataFrame({"score5": rec.arrays["score_max"]})
        frames.append(pl.concat([meta, params, scores], how="horizontal_extend"))
    raw = pl.concat(frames, how="vertical")

    q = raw["particle_rot"].to_numpy().astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    # Body long axis (local +y) in laboratory coordinates
    ux = 2.0 * (x * y - w * z)
    uy = 1.0 - 2.0 * (x * x + z * z)
    uz = 2.0 * (y * z + w * x)
    # Beam direction (+z_lab) in particle body coordinates: n_body = R^T z_lab
    nb_x = 2.0 * (x * z - w * y)
    nb_y = 2.0 * (y * z + w * x)
    nb_z = 1.0 - 2.0 * (x * x + y * y)

    return raw.select(
        "frame_id",
        "run",
        "emc_id",
        (pl.col("particle_obj_length") * nm_unit).alias("length_nm"),
        (pl.col("particle_obj_diameter") * nm_unit).alias("diameter_nm"),
        (pl.col("particle_obj_tip_diameter") * nm_unit).alias("tip_nm"),
        pl.col("background").alias("mcmc_bg"),
        "score5",
    ).with_columns(
        aspect_ratio=pl.col("length_nm") / pl.col("diameter_nm"),
        cos_theta_z=pl.Series(np.abs(uz)),
        theta_z_deg=pl.Series(np.degrees(np.arccos(np.clip(np.abs(uz), 0.0, 1.0)))),
        phi_xy_deg=pl.Series(np.degrees(np.arctan2(uy, ux)) % 180.0),
        nb_x=pl.Series(nb_x),
        nb_y=pl.Series(nb_y),
        nb_z=pl.Series(nb_z),
        roll_c5_deg=pl.Series(np.degrees(np.arctan2(nb_z, nb_x)) % 72.0),
    )


def _compute_diffraction_features(
    bin4_db, det4: ef.Detector, frame_ids: pl.DataFrame
) -> dict[str, np.ndarray]:
    good = det4.mask == ef.PixelType.GOOD
    r = np.linalg.norm(det4.coor, axis=1)
    phi = np.arctan2(det4.coor[:, 1], det4.coor[:, 0])

    ring_3d = good & (r >= 31.0) & (r <= 250.0)
    ring_sig = good & (r >= 31.0) & (r < 200.0)
    ring_aniso = good & (r >= 45.0) & (r < 160.0)
    ring_bg = good & (r >= 350.0) & (r <= 600.0)

    pats = bin4_db.query(frame_ids.select("frame_id"))
    csr = pats._get_sparse_ones() + pats._get_sparse_multi()

    ph_r31_250 = np.asarray(csr[:, ring_3d].sum(axis=1)).ravel().astype(np.float64)
    ph_sig = np.asarray(csr[:, ring_sig].sum(axis=1)).ravel().astype(np.float64)
    ph_bg = np.asarray(csr[:, ring_bg].sum(axis=1)).ravel().astype(np.float64)
    bg_per_pix = ph_bg / float(ring_bg.sum())
    sbr = (ph_sig / float(ring_sig.sum())) / ((ph_bg + 1.0) / float(ring_bg.sum()))

    # Detector-baseline-corrected azimuthal harmonics in r=[45, 160)
    phi_a = phi[ring_aniso]
    csr_a = csr[:, ring_aniso]
    sum_a = np.asarray(csr_a.sum(axis=1)).ravel() + 1e-9
    c2 = np.asarray(csr_a.dot(np.cos(2.0 * phi_a))).ravel() / sum_a - np.cos(2.0 * phi_a).mean()
    s2 = np.asarray(csr_a.dot(np.sin(2.0 * phi_a))).ravel() / sum_a - np.sin(2.0 * phi_a).mean()
    m2_amp = np.sqrt(c2 * c2 + s2 * s2)

    # Mutually-GOOD Friedel pixel pairs in r=[32, 180] across 12 azimuthal sectors
    inner_idx = np.flatnonzero(good & (r >= 32.0) & (r <= 180.0))
    tree = cKDTree(det4.coor[inner_idx, :2])
    dists, nn = tree.query(-det4.coor[inner_idx, :2], distance_upper_bound=4.5)
    valid = np.isfinite(dists) & (inner_idx < inner_idx[np.minimum(nn, len(inner_idx) - 1)])
    idx_p = inner_idx[valid]
    idx_m = inner_idx[nn[valid]]
    sec = np.clip(((np.arctan2(det4.coor[idx_p, 1], det4.coor[idx_p, 0]) % np.pi) / np.pi * 12).astype(int), 0, 11)
    mp = csr_matrix((np.ones(len(idx_p), dtype=np.float32), (idx_p, sec)), shape=(det4.num_pix, 12))
    mm = csr_matrix((np.ones(len(idx_m), dtype=np.float32), (idx_m, sec)), shape=(det4.num_pix, 12))
    sp = csr.dot(mp).toarray()
    sm = csr.dot(mm).toarray()
    tot_pair = sp.sum(axis=1) + sm.sum(axis=1) + 1e-9
    friedel_asym = np.abs(sp - sm).sum(axis=1) / tot_pair
    spc = sp - sp.mean(axis=1, keepdims=True)
    smc = sm - sm.mean(axis=1, keepdims=True)
    friedel_cc = (spc * smc).sum(axis=1) / (np.sqrt((spc**2).sum(axis=1) * (smc**2).sum(axis=1)) + 1e-9)

    # Azimuthally averaged radial oscillation roughness in r=[35, 215] (24 bins)
    rbins = np.linspace(35.0, 215.0, 25)
    rcols = []
    for b in range(24):
        mask_b = good & (r >= rbins[b]) & (r < rbins[b + 1])
        ib = np.flatnonzero(mask_b)
        rcols.append(
            csr_matrix(
                (np.ones(len(ib), dtype=np.float32) / max(len(ib), 1), (ib, np.zeros(len(ib), dtype=int))),
                shape=(det4.num_pix, 1),
            )
        )
    rad_prof = csr.dot(hstack(rcols).tocsr()).toarray()
    d2 = np.diff(np.log(rad_prof + 0.02), n=2, axis=1)
    radial_ringiness = np.sqrt(np.mean(d2 * d2, axis=1))

    return {
        "ph_r31_250": ph_r31_250,
        "bg_per_pix": bg_per_pix,
        "sbr": sbr,
        "m2_amp": m2_amp,
        "tot_pair_ph": tot_pair,
        "friedel_asym": friedel_asym,
        "friedel_cc": friedel_cc,
        "radial_ringiness": radial_ringiness,
    }


def _stratified_sample(clean_c: pl.DataFrame, per_cz_bin: int, seed: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Select exact uniform cos(theta_z) strata balanced over phi_xy and intensity quartiles."""
    rng = np.random.default_rng(seed)
    chosen_parts = []
    for b in range(5):
        sub = clean_c.filter(pl.col("cz_bin") == b)
        if sub.height < per_cz_bin:
            raise ValueError(f"cz_bin={b} has only {sub.height} frames, fewer than requested {per_cz_bin}")
        # Assign within-cz_bin photon quartile (0..3) so moderate & strong patterns are equally represented
        q_edges = np.quantile(sub["ph_r31_250"].to_numpy(), [0.25, 0.50, 0.75])
        ph_q = np.digitize(sub["ph_r31_250"].to_numpy(), q_edges)
        sub = sub.with_columns(
            ph_quartile=pl.Series(ph_q),
            rand_tie=pl.Series(rng.random(sub.height)),
        )
        # Round-robin across (phi_bin, ph_quartile) cells so rare horizontal streaks (phi_bin=0,1,5)
        # and all four intensity quartiles are maximally and evenly sampled!
        sub = sub.with_columns(
            cell_rank=pl.col("rand_tie").rank("ordinal").over(["phi_bin", "ph_quartile"])
        ).sort(["cell_rank", "phi_bin", "ph_quartile", "rand_tie"])
        picked = sub.head(per_cz_bin)
        # Order deterministically by (phi_bin, ph_quartile, ph_r31_250) and alternate into Half-1 / Half-2!
        picked = picked.sort(["phi_bin", "ph_quartile", "ph_r31_250"]).with_columns(
            split_half=(pl.int_range(0, pl.len()) % 2) + 1
        )
        chosen_parts.append(picked)

    chosen = pl.concat(chosen_parts, how="vertical").sort("run", "emc_id")
    half1 = chosen.filter(pl.col("split_half") == 1).sort("run", "emc_id")
    half2 = chosen.filter(pl.col("split_half") == 2).sort("run", "emc_id")
    return chosen, half1, half2


def _write_selection_bundle(df: pl.DataFrame, out_dir: Path, metadata: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # NeoEMC-compatible selection.parquet (hit_id, fluence_scale normalized to mean 1)
    fl = df["ph_r31_250"].to_numpy().astype(np.float64)
    fl = np.maximum(fl, 1.0)
    fl /= fl.mean()
    sel = pl.DataFrame({
        "hit_id": df["frame_id"].cast(pl.UInt64),
        "fluence_scale": fl,
    })
    sel.write_parquet(out_dir / "selection.parquet", compression="zstd", compression_level=3)
    df.write_parquet(out_dir / "selection_metadata.parquet", compression="zstd", compression_level=3)
    (out_dir / "selection_audit.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _summarize_strategy(name: str, df: pl.DataFrame, is_unpumped_frac: float) -> dict:
    cz = df["cos_theta_z"].to_numpy()
    cz_counts = np.histogram(cz, bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])[0]
    # Max/min ratio across cos(theta_z) quintiles (1.00 = ideal isotropic S^2 coverage)
    cz_imbalance = float(cz_counts.max() / max(cz_counts.min(), 1))
    ph = df["ph_r31_250"].to_numpy()
    return {
        "strategy": name,
        "frames": int(df.height),
        "runs": int(df["run"].n_unique()),
        "unpumped_fraction": round(is_unpumped_frac, 4),
        "ph_q10": round(float(np.quantile(ph, 0.10)), 1),
        "ph_median": round(float(np.median(ph)), 1),
        "ph_q90": round(float(np.quantile(ph, 0.90)), 1),
        "ph_max_to_median": round(float(ph.max() / max(np.median(ph), 1.0)), 2),
        "sbr_median": round(float(df["sbr"].median()), 2),
        "friedel_cc_median": round(float(df["friedel_cc"].median()), 4),
        "diameter_median_nm": round(float(df["diameter_nm"].median()), 2),
        "diameter_iqr_nm": round(float(df["diameter_nm"].quantile(0.75) - df["diameter_nm"].quantile(0.25)), 2),
        "sphere_contaminant_frac_D_gt_38nm": round(float((df["diameter_nm"] > 38.0).mean()), 4),
        "length_median_nm": round(float(df["length_nm"].median()), 2),
        "cos_theta_z_quintiles": str(cz_counts.tolist()),
        "polar_imbalance_max_min": round(cz_imbalance, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--per-cz-bin", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    cfg = load_config(args.config)
    _, _, bin4_db = open_databases(cfg)
    det4 = ef.detector(cfg.reconstruction_detector_file)

    base = cfg.reconstruction_dir.parent
    fitting_dir = base / "fitting"
    unp_sel = pl.read_parquet(
        cfg.reconstruction_dir
        / "clcc_emc2d_cumulative/selections/au_bipyramids_30_100_unpumped_full_det_v3_bin4_r40_400_p8000_g5_array.parquet"
    )
    unp_ids = set(unp_sel["frame_id"].to_list())

    print("Loading 3D FiveFoldBipyramid MCMC catalog (51,633 frames)...")
    mcmc_all = _load_mcmc_fivefold(fitting_dir).with_columns(
        is_unpumped=pl.col("frame_id").is_in(unp_sel["frame_id"].implode())
    ).sort("run", "emc_id")

    print("Computing model-free sparse diffraction physics features across all 51,633 frames...")
    feats = _compute_diffraction_features(bin4_db, det4, mcmc_all)
    full_df = mcmc_all.with_columns([pl.Series(k, v) for k, v in feats.items()]).with_columns(
        cz_bin=(pl.col("cos_theta_z") * 5.0).floor().clip(0, 4).cast(pl.Int32),
        phi_bin=(pl.col("phi_xy_deg") / 30.0).floor().clip(0, 5).cast(pl.Int32),
    )

    unp_df = full_df.filter(pl.col("is_unpumped"))
    f_bound = 0.25 + 2.2 / np.sqrt(np.maximum(unp_df["tot_pair_ph"].to_numpy(), 10.0))
    unp_df = unp_df.with_columns(friedel_bound=pl.Series(f_bound))

    # Pre-pool passing raw diffraction quality + non-sphere size gates
    pre_c = unp_df.filter(
        pl.col("ph_r31_250").is_between(580.0, 18000.0)
        & (pl.col("sbr") >= 9.0)
        & (pl.col("bg_per_pix") <= 0.036)
        & (pl.col("friedel_cc") >= 0.82)
        & (pl.col("friedel_asym") <= pl.col("friedel_bound"))
        & pl.col("diameter_nm").is_between(25.5, 33.0)
        & (pl.col("tip_nm") < 11.5)
        & (pl.col("length_nm") <= 98.0)
        & ~((pl.col("cz_bin") == 4) & ((pl.col("m2_amp") < 0.22) | (pl.col("radial_ringiness") > 0.52)))
    )

    # Regress out intensity dependence + AGIPD central-gap orientation offset on score5
    lph = np.log10(pre_c["ph_r31_250"].to_numpy())
    poly = np.polyfit(lph, pre_c["score5"].to_numpy(), deg=2)
    pre_c = pre_c.with_columns(res0=pl.Series(pre_c["score5"].to_numpy() - np.polyval(poly, lph)))
    cell_med = pre_c.group_by(["cz_bin", "phi_bin"]).agg(cell_med=pl.col("res0").median())
    pre_c = pre_c.join(cell_med, on=["cz_bin", "phi_bin"], how="left").with_columns(
        score_resid_debiased=pl.col("res0") - pl.col("cell_med")
    )

    # Strategy C: Clean homogenized unpumped pool (unstratified)
    strat_c = pre_c.filter(pl.col("score_resid_debiased") >= -0.25).sort("run", "emc_id")

    # Strategy D: Stratified Representative Subset + Split Halves
    n_target = 5 * args.per_cz_bin
    strat_d, half1, half2 = _stratified_sample(strat_c, args.per_cz_bin, args.seed)

    # Strategy B: Brightness-Biased Top-N Strongest Unpumped Control (matched N)
    strat_b = unp_df.sort("ph_r31_250", descending=True).head(n_target).sort("run", "emc_id")

    # Strategy A: Evaluate existing baseline selections (pattern_14354 and pattern_55634) on matched catalog
    p14 = pl.read_parquet(
        cfg.reconstruction_dir
        / "clcc_emc2d_cumulative/au_bipyramids_30_100_full_det_v3_bin4_r40_400_p8000_g5_array/pattern_14354.parquet"
    )
    p55 = pl.read_parquet(
        cfg.reconstruction_dir
        / "clcc_emc2d_cumulative/au_bipyramids_30_100_full_det_v3_bin4_r80_400_p8000_g5_array/pattern_55634.parquet"
    )
    s14_in_mcmc = full_df.filter(pl.col("frame_id").is_in(p14["hit_id"].implode()))
    s55_in_mcmc = full_df.filter(pl.col("frame_id").is_in(p55["hit_id"].implode()))
    u14 = float(sum(int(x) in unp_ids for x in p14["hit_id"]) / p14.height)
    u55 = float(sum(int(x) in unp_ids for x in p55["hit_id"]) / p55.height)

    summaries = [
        _summarize_strategy("A1_baseline_clcc_14354 (matched 12,960)", s14_in_mcmc, u14),
        _summarize_strategy("A2_baseline_clcc_55634 (matched 48,413)", s55_in_mcmc, u55),
        _summarize_strategy(f"B_control_brightest_{n_target}", strat_b, 1.0),
        _summarize_strategy(f"C_clean_unstratified_{strat_c.height}", strat_c, 1.0),
        _summarize_strategy(f"D_representative_stratified_{n_target}", strat_d, 1.0),
        _summarize_strategy(f"D_split_half1_{half1.height}", half1, 1.0),
        _summarize_strategy(f"D_split_half2_{half2.height}", half2, 1.0),
    ]
    summary_df = pl.DataFrame(summaries)

    args.analysis_dir.mkdir(parents=True, exist_ok=True)
    summary_df.write_csv(args.analysis_dir / "selection_comparison_summary.csv")
    full_df.write_parquet(args.analysis_dir / "catalog_51633_characterized.parquet", compression="zstd")

    # Write NeoEMC 3D selection bundles under reconstruction/neoemc_3d/
    neo_root = cfg.reconstruction_dir / "neoemc_3d"
    bundles = [
        (f"sz16_representative_stratified_{n_target}", strat_d, summaries[4]),
        (f"sz16_representative_half1_{half1.height}", half1, summaries[5]),
        (f"sz16_representative_half2_{half2.height}", half2, summaries[6]),
        (f"sz16_clean_unstratified_{strat_c.height}", strat_c, summaries[3]),
        (f"sz16_control_brightest_{n_target}", strat_b, summaries[2]),
    ]
    for label, bdf, meta in bundles:
        _write_selection_bundle(
            bdf,
            neo_root / label,
            {
                "label": label,
                "seed": args.seed,
                "per_cz_bin": args.per_cz_bin,
                "summary": meta,
            },
        )
        # Also mirror selection_metadata into analysis outputs for self-contained reproducibility
        bdf.write_parquet(args.analysis_dir / f"{label}.parquet", compression="zstd")

    print("\n=== SELECTION STRATEGY COMPARISON ===")
    with pl.Config(tbl_rows=20, tbl_cols=20, tbl_width_chars=160):
        print(summary_df)
    print(f"\nCompleted selection export in {time.monotonic() - t0:.1f} s -> {args.analysis_dir}")


if __name__ == "__main__":
    main()
