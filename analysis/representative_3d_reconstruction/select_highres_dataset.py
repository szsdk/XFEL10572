"""3D Reference-Guided High-Resolution Single-Particle Dataset Selection for SZ-16.

Expands the clean unpumped gold pentagonal bipyramid dataset from N=1,000 to N~5,000+ patterns
to push 3D diffraction resolution into larger q (r=[31, 480] px, q_max=0.274 nm^-1, d_min=3.65 nm)
through three physics-driven selection advances:

1. Full-beamtime unpumped scan + far-field background decoupling:
   Evaluates all 97,337 pulse-resolved unpumped hits in ``Au bipyramids 30-100`` (both inside and
   outside the 51,633-frame MCMC subset), measuring instrumental gas background at r=[620, 820] px
   so genuine high-q coherent diffraction at r=[350, 500] px on bright focal-center monomer hits
   (up to 55,000 core photons, >40x below AGIPD pixel saturation) is never self-penalized.
2. GPU 5-Model 3D Poisson Log-Likelihood Classifier (SO(3) marginal/ML evidence):
   Scores every clean Friedel-symmetric single-particle hit across 25,680 orientations (qdiv=8)
   against five 3D reference models built from the validated 385^3 PR-ID5 bipyramid reconstruction:
   - M0_bipy30 (canonical D=29.6 nm x L=79.3 nm 3D bipyramid)
   - M1_bipy25 (0.85x scaled, D~25.2 nm)
   - M2_bipy34 (1.16x scaled, D~34.3 nm)
   - M3_bipy42 (1.42x scaled, D~42.0 nm byproduct/sphere scale)
   - M4_iso    (spherically averaged 1D shell profile of M0_bipy30; zero-anisotropy null)
   This measures 3D ML orientation (cos_theta_z_3d, phi_xy_3d), 3D particle diameter D_3d_est_nm,
   3D anisotropic bipyramid log-likelihood gain per photon, and monomer goodness-of-fit — rescuing
   mis-fitted MCMC frames while strictly rejecting spheres, thick rods, and multi-particle dimers.
3. High-q SNR enrichment + soft-balanced 3D orientation coverage:
   Drops low-fluence halo hits (<850 core photons) that contribute pure carrier-gas noise at high q,
   retains all clean tilted/side-on bipyramids (cz_bin_3d = 0..3), and softly caps only the end-on
   pole (cz_bin_3d = 4) at <=1.75x the largest tilted bin balanced across azimuth phi_xy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import emcfile as ef
import h5py
import numpy as np
import polars as pl
from scipy.ndimage import affine_transform
from scipy.sparse import csr_matrix, hstack
from scipy.spatial import cKDTree

from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.db import open_databases


def _compute_wide_aperture_features(
    bin4_db, det4: ef.Detector, frame_df: pl.DataFrame, chunk_size: int = 25000
) -> dict[str, np.ndarray]:
    good = det4.mask == ef.PixelType.GOOD
    r = np.linalg.norm(det4.coor, axis=1)
    phi = np.arctan2(det4.coor[:, 1], det4.coor[:, 0])

    ring_31_250 = good & (r >= 31.0) & (r <= 250.0)
    ring_31_300 = good & (r >= 31.0) & (r <= 300.0)
    ring_250_375 = good & (r > 250.0) & (r <= 375.0)
    ring_375_480 = good & (r > 375.0) & (r <= 480.0)
    ring_sig = good & (r >= 31.0) & (r < 200.0)
    ring_aniso = good & (r >= 45.0) & (r < 160.0)
    ring_far_bg = good & (r >= 620.0) & (r <= 820.0)

    phi_a = phi[ring_aniso]
    cos2 = np.cos(2.0 * phi_a)
    sin2 = np.sin(2.0 * phi_a)
    c2_base = float(cos2.mean())
    s2_base = float(sin2.mean())

    inner_idx = np.flatnonzero(good & (r >= 32.0) & (r <= 180.0))
    tree = cKDTree(det4.coor[inner_idx, :2])
    dists, nn = tree.query(-det4.coor[inner_idx, :2], distance_upper_bound=4.5)
    valid = np.isfinite(dists) & (inner_idx < inner_idx[np.minimum(nn, len(inner_idx) - 1)])
    idx_p = inner_idx[valid]
    idx_m = inner_idx[nn[valid]]
    sec = np.clip(((np.arctan2(det4.coor[idx_p, 1], det4.coor[idx_p, 0]) % np.pi) / np.pi * 12).astype(int), 0, 11)
    mp = csr_matrix((np.ones(len(idx_p), dtype=np.float32), (idx_p, sec)), shape=(det4.num_pix, 12))
    mm = csr_matrix((np.ones(len(idx_m), dtype=np.float32), (idx_m, sec)), shape=(det4.num_pix, 12))

    rbins = np.linspace(35.0, 215.0, 25)
    rcols = []
    for b in range(24):
        ib = np.flatnonzero(good & (r >= rbins[b]) & (r < rbins[b + 1]))
        rcols.append(
            csr_matrix(
                (np.ones(len(ib), dtype=np.float32) / max(len(ib), 1), (ib, np.zeros(len(ib), dtype=int))),
                shape=(det4.num_pix, 1),
            )
        )
    rmat = hstack(rcols).tocsr()

    n_tot = frame_df.height
    out = {
        k: np.zeros(n_tot, dtype=np.float64)
        for k in (
            "ph_r31_250",
            "ph_r31_300",
            "ph_r250_375",
            "ph_r375_480",
            "bg_far_per_pix",
            "sbr_far",
            "max_core_px",
            "m2_amp",
            "tot_pair_ph",
            "friedel_asym",
            "friedel_cc",
            "radial_ringiness",
            "bessel_min_r_px",
        )
    }
    r_mid_bins = 0.5 * (rbins[:-1] + rbins[1:])

    for start in range(0, n_tot, chunk_size):
        end = min(start + chunk_size, n_tot)
        sl = slice(start, end)
        pats = bin4_db.query(frame_df.slice(start, end - start).select("frame_id"))
        csr = pats._get_sparse_ones() + pats._get_sparse_multi()

        out["ph_r31_250"][sl] = np.asarray(csr[:, ring_31_250].sum(axis=1)).ravel()
        out["ph_r31_300"][sl] = np.asarray(csr[:, ring_31_300].sum(axis=1)).ravel()
        out["ph_r250_375"][sl] = np.asarray(csr[:, ring_250_375].sum(axis=1)).ravel()
        out["ph_r375_480"][sl] = np.asarray(csr[:, ring_375_480].sum(axis=1)).ravel()

        ph_sig = np.asarray(csr[:, ring_sig].sum(axis=1)).ravel()
        ph_far = np.asarray(csr[:, ring_far_bg].sum(axis=1)).ravel()
        out["bg_far_per_pix"][sl] = ph_far / float(ring_far_bg.sum())
        out["sbr_far"][sl] = (ph_sig / float(ring_sig.sum())) / ((ph_far + 1.0) / float(ring_far_bg.sum()))
        out["max_core_px"][sl] = np.asarray(csr[:, ring_31_250].max(axis=1).toarray()).ravel()

        csr_a = csr[:, ring_aniso]
        sum_a = np.asarray(csr_a.sum(axis=1)).ravel() + 1e-9
        c2 = np.asarray(csr_a.dot(cos2)).ravel() / sum_a - c2_base
        s2 = np.asarray(csr_a.dot(sin2)).ravel() / sum_a - s2_base
        out["m2_amp"][sl] = np.sqrt(c2 * c2 + s2 * s2)

        sp = csr.dot(mp).toarray()
        sm = csr.dot(mm).toarray()
        tp = sp.sum(axis=1) + sm.sum(axis=1) + 1e-9
        out["tot_pair_ph"][sl] = tp
        out["friedel_asym"][sl] = np.abs(sp - sm).sum(axis=1) / tp
        spc = sp - sp.mean(axis=1, keepdims=True)
        smc = sm - sm.mean(axis=1, keepdims=True)
        out["friedel_cc"][sl] = (spc * smc).sum(axis=1) / (np.sqrt((spc ** 2).sum(axis=1) * (smc ** 2).sum(axis=1)) + 1e-9)

        rad_prof = csr.dot(rmat).toarray()
        lrad = np.log(rad_prof + 0.02)
        d2 = np.diff(lrad, n=2, axis=1)
        out["radial_ringiness"][sl] = np.sqrt(np.mean(d2 * d2, axis=1))
        # Local dip index in r in [46, 106] px (bins 1..9) separating D~42nm spheres (dip ~56 px) from D~30nm bipyramids (~72 px)
        dip_rel = lrad[:, 1:10] - np.linspace(0.0, 1.0, 9)[None, :] * (lrad[:, 9:10] - lrad[:, 1:2])
        out["bessel_min_r_px"][sl] = r_mid_bins[1 + np.argmin(dip_rel, axis=1)]

    return out


def _scale_coherent_3d_volume(coh_30: np.ndarray, size_ratio: float) -> np.ndarray:
    """Scale particle linear dimensions by size_ratio via Fourier scaling I_lambda(q) = I_1(lambda * q)."""
    n = coh_30.shape[0]
    c = np.full(3, 0.5 * (n - 1.0), dtype=np.float64)
    # Output voxel q maps to input voxel size_ratio * q in coh_30
    mat = np.eye(3, dtype=np.float64) * float(size_ratio)
    offset = c - mat @ c
    scaled = affine_transform(coh_30, mat, offset=offset, order=1, mode="nearest")
    return np.maximum(scaled, 0.0).astype(np.float32)


def _spherical_average_3d_volume(vol: np.ndarray) -> np.ndarray:
    n = vol.shape[0]
    c = np.float32(0.5 * (n - 1.0))
    ax = np.arange(n, dtype=np.float32) - c
    rr = np.rint(np.sqrt(ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2)).astype(np.int32)
    max_s = int(rr.max())
    cnt = np.bincount(rr.ravel(), minlength=max_s + 1)
    tot = np.bincount(rr.ravel(), weights=vol.ravel(), minlength=max_s + 1)
    prof = np.zeros(max_s + 1, dtype=np.float32)
    np.divide(tot, cnt, out=prof, where=cnt > 0)
    return prof[rr].astype(np.float32)


def _score_model_gpu(
    vol_3d: np.ndarray,
    env,
    init_fl: np.ndarray,
    quats,
    beta: float = 0.02,
    n_fl_passes: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact 3D ML Poisson log-likelihood, best rotation index, and ML fluence on GPU."""
    import cupy as cp
    import neoemc as ne
    import neoemc.cuda.model as nm

    res_stg = ne.rescaling_fluence([init_fl.copy()], data_over_proc=False)
    env.res_stg = res_stg
    model = nm.Poisson(vol_3d.astype(np.float32), res_stg, beta=beta, sym_type="IA", store_weight=False)
    model.para.cutoff = 25.0
    models = [model]

    logw = np.log(np.asarray(quats.weights, dtype=np.float64))
    ph_np = cp.asnumpy(env.photon_counts[0]).astype(np.float64)

    for p in range(n_fl_passes + 1):
        env.para.update_res = False
        ne.gen_lpd(models, p, env)
        dist0 = env.lpd[0]
        vmax = dist0.data_[0].argvmax(axis=0)
        best_rot = np.clip(vmax["index"].astype(np.int32), 0, len(quats) - 1)
        if p < n_fl_passes:
            tt_raw = env.tomo_total[0]
            if hasattr(tt_raw, "get"):
                tt_np = tt_raw.get().astype(np.float64)
            elif isinstance(tt_raw, (list, tuple)):
                tt_np = np.concatenate([x.get() if hasattr(x, "get") else np.asarray(x) for x in tt_raw]).astype(np.float64)
            else:
                tt_np = np.asarray(tt_raw, dtype=np.float64)
            denom = tt_np[best_rot]
            valid = np.isfinite(denom) & (denom > 1e-12)
            cur_fl = np.concatenate(list(res_stg)).astype(np.float64)
            upd = np.where(valid, np.maximum(ph_np, 1.0) / np.maximum(denom, 1e-12), cur_fl)
            upd = np.clip(upd, 1e-4 * np.median(upd), 500.0 * np.median(upd))
            res_stg.update([upd])

    final_fl = np.concatenate(list(res_stg)).astype(np.float64)
    # Exact profile Poisson log-likelihood (including + K_i * log(phi_i) omitted inside neoemc orientation kernel!)
    max_ll = (vmax["value"].astype(np.float64) / float(beta)) - logw[best_rot] + ph_np * np.log(np.maximum(final_fl, 1e-18))
    return max_ll, best_rot, final_fl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--qdiv", type=int, default=8)
    parser.add_argument("--end-on-cap-ratio", type=float, default=1.35)
    parser.add_argument("--reuse-scored", action="store_true")
    parser.add_argument("--seed", type=int, default=20261119)
    args = parser.parse_args()

    t0 = time.monotonic()
    repo_dir = Path(__file__).resolve().parents[2]
    analysis_dir = Path(__file__).resolve().parent
    outputs_dir = analysis_dir / "outputs"
    cfg = load_config((repo_dir / args.config).resolve() if not args.config.is_absolute() else args.config)

    meta_df, _, bin4_db = open_databases(cfg)
    det4 = ef.detector(cfg.reconstruction_detector_file)
    scored_cache = outputs_dir / "highres_candidates_3d_scored.parquet"

    if args.reuse_scored and scored_cache.is_file():
        print(f"Loading cached 3D-scored candidates from {scored_cache}...", flush=True)
        cand = pl.read_parquet(scored_cache)
    else:
        import cupy as cp
        import neoemc as ne
        import neoemc.cuda as nc
        import neoemc.cuda.model as nm
        from neoemc.latent import quats_to_matrix

        unp_sel = pl.read_parquet(
            cfg.reconstruction_dir
            / "clcc_emc2d_cumulative/selections/au_bipyramids_30_100_unpumped_full_det_v3_bin4_r40_400_p8000_g5_array.parquet"
        )
        unp_meta = meta_df.join(unp_sel.select("frame_id"), on="frame_id", how="inner").sort("run", "emc_id")
        print(f"Scanning all {unp_meta.height:,} pulse-resolved unpumped Au bipyramid hits...", flush=True)

        feats = _compute_wide_aperture_features(bin4_db, det4, unp_meta)
        all_unp = unp_meta.with_columns([pl.Series(k, v) for k, v in feats.items()])

        cat51 = pl.read_parquet(outputs_dir / "catalog_51633_characterized.parquet").select(
            "frame_id",
            pl.col("diameter_nm").alias("mcmc_diameter_nm"),
            pl.col("length_nm").alias("mcmc_length_nm"),
            pl.col("tip_nm").alias("mcmc_tip_nm"),
            pl.col("cos_theta_z").alias("mcmc_cos_theta_z"),
            pl.col("score5").alias("mcmc_score5"),
        )
        all_unp = all_unp.join(cat51, on="frame_id", how="left").with_columns(
            f_bound=0.25 + 2.2 / pl.col("tot_pair_ph").clip(lower_bound=10.0).sqrt()
        )

        cand = all_unp.filter(
            pl.col("ph_r31_250").is_between(700.0, 55000.0)
            & (pl.col("bg_far_per_pix") <= 0.025)
            & (pl.col("sbr_far") >= 10.5)
            & (pl.col("max_core_px") <= 2200.0)
            & (pl.col("friedel_cc") >= 0.80)
            & (pl.col("friedel_asym") <= pl.col("f_bound"))
        ).sort("run", "emc_id")
        print(
            f"Stage 1 model-free single-particle candidates: {cand.height:,} "
            f"(in MCMC: {cand.filter(pl.col('mcmc_diameter_nm').is_not_null()).height:,}, "
            f"outside MCMC: {cand.filter(pl.col('mcmc_diameter_nm').is_null()).height:,})",
            flush=True,
        )

        ref_h5 = cfg.reconstruction_dir / "neoemc_3d/sz16_rep1000_pr_optq375_ia_to_id5/reconstruction.h5"
        with h5py.File(ref_h5, "r") as fh:
            v_raw = fh["intensity"][:].astype(np.float32)
            v_coh = fh["intensity_pr_clean"][:].astype(np.float32)
            coord_scale = float(fh.attrs["coordinate_scale"])
        gas_3d = np.maximum(v_raw - v_coh, 0.0).astype(np.float32)

        m0_bipy30 = (v_coh + gas_3d).astype(np.float32)
        m1_bipy25 = (_scale_coherent_3d_volume(v_coh, 0.85) + gas_3d).astype(np.float32)
        m2_bipy34 = (_scale_coherent_3d_volume(v_coh, 1.16) + gas_3d).astype(np.float32)
        m3_bipy42 = (_scale_coherent_3d_volume(v_coh, 1.42) + gas_3d).astype(np.float32)
        m4_iso = (_spherical_average_3d_volume(v_coh) + gas_3d).astype(np.float32)

        radii = np.linalg.norm(det4.coor, axis=1)
        retained = (det4.mask == ef.PixelType.GOOD) & (radii >= 31.0) & (radii <= 300.0)
        cropped = det4[retained]
        det_score = ef.Detector(
            cropped.coor * coord_scale,
            cropped.factor,
            cropped.mask,
            cropped.detd * coord_scale,
            cropped.ewald_rad * coord_scale,
        )

        pats_cand = bin4_db.query(cand.select("frame_id"))[:, retained]
        data_h = ne.dataset([pats_cand], [det_score], data_over_proc=False)
        ph_score = np.maximum(np.asarray(data_h[0].patterns.sum(axis=1), dtype=np.float64).ravel(), 1.0)
        init_fl = ph_score / ph_score.mean()
        env = ne.misc.DotDict()
        env.data_h = data_h
        env.data = nc.to_cuda(data_h)
        env.para = ne.misc.DotDict(beta_imporve=1.0, update_res=False)
        env.res_updater_type = nm.UpdateRescalingFactor
        env.data_lpd = ne.photon_dataset.get_expand_dataset(env.data)
        env.photon_counts = [cp.asarray(ph_score, dtype=cp.float32)]

        quats = ne.cell600_quats(args.qdiv)
        env.latent = [quats]
        rots_mat = quats_to_matrix(quats)

        print(f"Scoring {cand.height:,} candidates on GPU across {len(quats):,} orientations x 5 3D models...", flush=True)
        t_gpu = time.monotonic()
        ll_30, rot_30, fl_30 = _score_model_gpu(m0_bipy30, env, init_fl, quats, beta=0.02, n_fl_passes=2)
        ll_25, _, _ = _score_model_gpu(m1_bipy25, env, fl_30, quats, beta=0.02, n_fl_passes=1)
        ll_34, _, _ = _score_model_gpu(m2_bipy34, env, fl_30, quats, beta=0.02, n_fl_passes=1)
        ll_42, _, _ = _score_model_gpu(m3_bipy42, env, fl_30, quats, beta=0.02, n_fl_passes=1)
        ll_iso, _, _ = _score_model_gpu(m4_iso, env, fl_30, quats, beta=0.02, n_fl_passes=1)
        print(f"Finished 5-model 3D GPU scoring in {time.monotonic() - t_gpu:.1f}s", flush=True)

        u_lab = rots_mat[rot_30, 2, :]
        cz_3d = np.abs(u_lab[:, 2])
        phi_3d = np.degrees(np.arctan2(u_lab[:, 1], u_lab[:, 0])) % 180.0

        x_s = np.log(np.array([0.85, 1.00, 1.16]))
        y_mat = np.column_stack([ll_25, ll_30, ll_34]) / ph_score[:, None]
        V = np.column_stack([x_s ** 2, x_s, np.ones(3)])
        coef = y_mat @ np.linalg.inv(V).T
        a_par, b_par = coef[:, 0], coef[:, 1]
        x_peak = np.where(a_par < -1e-4, np.clip(-b_par / (2.0 * np.minimum(a_par, -1e-4)), -0.25, 0.30), np.where(ll_34 > ll_25, 0.20, -0.20))
        d_3d_nm = 29.57 * np.exp(x_peak)

        cand = cand.with_columns(
            fluence_3d=pl.Series(fl_30 / fl_30.mean()),
            cos_theta_z_3d=pl.Series(cz_3d),
            phi_xy_3d_deg=pl.Series(phi_3d),
            cz_bin_3d=pl.Series(np.clip(np.floor(cz_3d * 5.0).astype(np.int32), 0, 4)),
            phi_bin_3d=pl.Series(np.clip(np.floor(phi_3d / 30.0).astype(np.int32), 0, 5)),
            d_3d_est_nm=pl.Series(d_3d_nm),
            ll_30_per_ph=pl.Series(ll_30 / ph_score),
            aniso_ll_per_ph=pl.Series((ll_30 - ll_iso) / ph_score),
            vs42_ll_per_ph=pl.Series((ll_30 - ll_42) / ph_score),
            size_margin_per_ph=pl.Series((ll_30 - np.maximum(ll_25, ll_34)) / ph_score),
            hiq_excess_ph=pl.Series(
                np.maximum(cand["ph_r250_375"].to_numpy() - cand["bg_far_per_pix"].to_numpy() * 1.28 * 9576.0, 0.0)
                + 2.0 * np.maximum(cand["ph_r375_480"].to_numpy() - cand["bg_far_per_pix"].to_numpy() * 1.18 * 10100.0, 0.0)
            ),
        )
        cand.write_parquet(scored_cache, compression="zstd", compression_level=3)

    canon_chk = cand.filter(pl.col("mcmc_diameter_nm").is_between(26.0, 33.0) & (pl.col("aniso_ll_per_ph") > 0.04))
    cz_corr = float(np.corrcoef(canon_chk["cos_theta_z_3d"].to_numpy(), canon_chk["mcmc_cos_theta_z"].to_numpy())[0, 1])
    print(f"Validation: corr(cos_theta_z_3d, mcmc_cos_theta_z) = {cz_corr:.4f} on {canon_chk.height:,} canonical frames", flush=True)

    # Stage 2: 3D Bayesian Canonical Monomer Bipyramid Gate
    # Rescues pentagon-apothem MCMC misfits (mcmc_D ~ 23.9 nm = 29.6*cos(36 deg)) while blocking D>36.5 nm spheres!
    pre_monomer = cand.filter(
        pl.col("d_3d_est_nm").is_between(25.8, 33.6)
        & (pl.col("vs42_ll_per_ph") >= 0.010)
        & (
            ((pl.col("cz_bin_3d") < 4) & (pl.col("aniso_ll_per_ph") >= 0.035))
            | (
                (pl.col("cz_bin_3d") == 4)
                & (pl.col("aniso_ll_per_ph") >= 0.008)
                & (pl.col("m2_amp") >= 0.20)
                & (pl.col("radial_ringiness") <= 0.52)
                & (pl.col("bessel_min_r_px") >= 60.0)
            )
        )
        & (pl.col("mcmc_diameter_nm").is_null() | (pl.col("mcmc_diameter_nm") <= 36.5))
    )

    lph = np.log10(pre_monomer["ph_r31_300"].to_numpy())
    poly = np.polyfit(lph, pre_monomer["ll_30_per_ph"].to_numpy(), deg=2)
    pre_monomer = pre_monomer.with_columns(
        ll_res0=pl.Series(pre_monomer["ll_30_per_ph"].to_numpy() - np.polyval(poly, lph))
    )
    cell_med = pre_monomer.group_by(["cz_bin_3d", "phi_bin_3d"]).agg(cell_med=pl.col("ll_res0").median())
    pre_monomer = pre_monomer.join(cell_med, on=["cz_bin_3d", "phi_bin_3d"], how="left").with_columns(
        monomer_fit_resid=pl.col("ll_res0") - pl.col("cell_med")
    )
    q10_cut = float(pre_monomer["monomer_fit_resid"].quantile(0.10))
    clean_pool = pre_monomer.filter(pl.col("monomer_fit_resid") >= q10_cut).sort("run", "emc_id")
    print(f"Stage 2 clean 3D-verified canonical monomer pool: {clean_pool.height:,} frames", flush=True)
    print(clean_pool.group_by("cz_bin_3d").agg(
        pl.len(),
        pl.col("ph_r31_250").median().alias("med_ph"),
        pl.col("ph_r375_480").sum().alias("sum_ph_375_480"),
        pl.col("d_3d_est_nm").median().alias("med_D3d"),
        pl.col("mcmc_diameter_nm").median().alias("med_Dmcmc"),
    ).sort("cz_bin_3d"), flush=True)

    # Stage 3: Soft-Balanced 3D Orientation Coverage + High-q SNR Prioritization on end-on pole
    tilted_counts = [clean_pool.filter(pl.col("cz_bin_3d") == b).height for b in range(4)]
    end_on_cap = int(round(args.end_on_cap_ratio * max(tilted_counts)))
    parts = []
    for b in range(5):
        sub = clean_pool.filter(pl.col("cz_bin_3d") == b)
        if b == 4 and sub.height > end_on_cap:
            # Rank within each azimuthal sector phi_bin_3d by high-q signal + 3D fit quality so azimuth stays uniform!
            sub = sub.with_columns(
                quality_score=pl.col("ph_r31_250").log10() + 3.0 * pl.col("monomer_fit_resid") + 2.0 * pl.col("aniso_ll_per_ph")
            ).with_columns(
                phi_rank=pl.col("quality_score").rank("ordinal", descending=True).over("phi_bin_3d")
            ).sort(["phi_rank", "phi_bin_3d"]).head(end_on_cap)

        # Deterministic interleaved split halves balanced across (phi_bin_3d, ph_r31_250)
        sub = sub.sort(["phi_bin_3d", "ph_r31_250"]).with_columns(
            split_half=(pl.int_range(0, pl.len()) % 2) + 1
        )
        parts.append(sub)

    selected = pl.concat(parts, how="vertical").sort("run", "emc_id")
    # Normalize fluence_3d to mean 1.0 across selected dataset
    fl_sel = selected["fluence_3d"].to_numpy().astype(np.float64)
    fl_sel /= fl_sel.mean()
    selected = selected.with_columns(fluence_scale=pl.Series(fl_sel))

    half1 = selected.filter(pl.col("split_half") == 1).sort("run", "emc_id")
    half2 = selected.filter(pl.col("split_half") == 2).sort("run", "emc_id")

    n_sel = selected.height
    tag_full = f"sz16_expanded_highres_{n_sel}"
    tag_h1 = f"sz16_expanded_half1_{half1.height}"
    tag_h2 = f"sz16_expanded_half2_{half2.height}"

    neo_root = cfg.reconstruction_dir / "neoemc_3d"
    for label, bdf in [(tag_full, selected), (tag_h1, half1), (tag_h2, half2)]:
        odir = neo_root / label
        odir.mkdir(parents=True, exist_ok=True)
        fl_b = bdf["fluence_scale"].to_numpy().astype(np.float64)
        fl_b /= fl_b.mean()
        pl.DataFrame({
            "hit_id": bdf["frame_id"].cast(pl.UInt64),
            "fluence_scale": fl_b,
        }).write_parquet(odir / "selection.parquet", compression="zstd", compression_level=3)
        bdf.write_parquet(odir / "selection_metadata.parquet", compression="zstd", compression_level=3)
        bdf.write_parquet(outputs_dir / f"{label}.parquet", compression="zstd", compression_level=3)

    # Also write fixed canonical aliases for downstream scripts
    for alias, bdf in [
        ("sz16_highres_full", selected),
        ("sz16_highres_half1", half1),
        ("sz16_highres_half2", half2),
    ]:
        odir = neo_root / alias
        odir.mkdir(parents=True, exist_ok=True)
        fl_b = bdf["fluence_scale"].to_numpy().astype(np.float64)
        fl_b /= fl_b.mean()
        pl.DataFrame({
            "hit_id": bdf["frame_id"].cast(pl.UInt64),
            "fluence_scale": fl_b,
        }).write_parquet(odir / "selection.parquet", compression="zstd", compression_level=3)
        bdf.write_parquet(outputs_dir / f"{alias}.parquet", compression="zstd", compression_level=3)

        # Preserve full cached file when reusing; write cache only when freshly computed on GPU
        pass

    # Summary comparison against previous N=1,000 dataset
    old1000 = pl.read_parquet(outputs_dir / "sz16_representative_stratified_1000.parquet")
    old_feats = _compute_wide_aperture_features(bin4_db, det4, old1000.select("frame_id", "run", "emc_id"))
    old_coh_375_480 = float(np.maximum(old_feats["ph_r375_480"] - old_feats["bg_far_per_pix"] * 1.18 * 10100.0, 0.0).sum())
    new_coh_375_480 = float(np.maximum(selected["ph_r375_480"].to_numpy() - selected["bg_far_per_pix"].to_numpy() * 1.18 * 10100.0, 0.0).sum())
    old_coh_250_375 = float(np.maximum(old_feats["ph_r250_375"] - old_feats["bg_far_per_pix"] * 1.28 * 9576.0, 0.0).sum())
    new_coh_250_375 = float(np.maximum(selected["ph_r250_375"].to_numpy() - selected["bg_far_per_pix"].to_numpy() * 1.28 * 9576.0, 0.0).sum())

    cz_hist = np.histogram(selected["cos_theta_z_3d"].to_numpy(), bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])[0]
    mcmc_present = selected.filter(pl.col("mcmc_diameter_nm").is_not_null())
    n_non_mcmc_rescued = int(selected.filter(pl.col("mcmc_diameter_nm").is_null()).height)
    n_not_in_old1000 = int(selected.filter(~pl.col("frame_id").is_in(old1000["frame_id"].implode())).height)

    summary = {
        "old_n_frames": int(old1000.height),
        "new_n_frames": int(selected.height),
        "half1_frames": int(half1.height),
        "half2_frames": int(half2.height),
        "new_runs": int(selected["run"].n_unique()),
        "newly_added_frames_vs_old1000": n_not_in_old1000,
        "rescued_outside_mcmc_frames": n_non_mcmc_rescued,
        "old_core_photons_total": round(float(old1000["ph_r31_250"].sum()), 0),
        "new_core_photons_total": round(float(selected["ph_r31_250"].sum()), 0),
        "core_photon_gain_factor": round(float(selected["ph_r31_250"].sum() / old1000["ph_r31_250"].sum()), 2),
        "old_est_coherent_photons_r250_375": round(old_coh_250_375, 0),
        "new_est_coherent_photons_r250_375": round(new_coh_250_375, 0),
        "r250_375_coherent_photon_gain_factor": round(new_coh_250_375 / max(old_coh_250_375, 1.0), 2),
        "old_est_coherent_photons_r375_480": round(old_coh_375_480, 0),
        "new_est_coherent_photons_r375_480": round(new_coh_375_480, 0),
        "r375_480_coherent_photon_gain_factor": round(new_coh_375_480 / max(old_coh_375_480, 1.0), 2),
        "new_ph_median": round(float(selected["ph_r31_250"].median()), 1),
        "new_ph_q10": round(float(selected["ph_r31_250"].quantile(0.10)), 1),
        "new_ph_q90": round(float(selected["ph_r31_250"].quantile(0.90)), 1),
        "new_sbr_far_median": round(float(selected["sbr_far"].median()), 1),
        "new_friedel_cc_median": round(float(selected["friedel_cc"].median()), 4),
        "new_d3d_median_nm": round(float(selected["d_3d_est_nm"].median()), 2),
        "new_d3d_iqr_nm": round(float(selected["d_3d_est_nm"].quantile(0.75) - selected["d_3d_est_nm"].quantile(0.25)), 2),
        "mcmc_diameter_median_nm": round(float(mcmc_present["mcmc_diameter_nm"].median()), 2),
        "mcmc_length_median_nm": round(float(mcmc_present["mcmc_length_nm"].median()), 2),
        "mcmc_sphere_frac_D_gt_38nm": round(float((mcmc_present["mcmc_diameter_nm"] > 38.0).mean()), 4),
        "cos_theta_z_3d_quintiles": cz_hist.tolist(),
        "polar_imbalance_max_min": round(float(cz_hist.max() / max(cz_hist.min(), 1)), 2),
        "cz_3d_vs_mcmc_corr": round(cz_corr, 4),
    }
    (outputs_dir / "highres_selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== EXPANDED HIGH-RESOLUTION SELECTION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Total elapsed: {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
