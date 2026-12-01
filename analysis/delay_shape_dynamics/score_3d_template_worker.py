"""GPU 8-Model Anisotropic 3D Reference Scorer powered by SZ-16's sub-4 nm D5h-UDPR volume.

Evaluates every SZ-16 Stage-1 candidate hit across 25,680 600-cell orientations (qdiv=8, r=[31, 300] px)
against an 8-model 3D Poisson log-likelihood perturbation stencil built from SZ-16's flagship
True-D5h Uniform-Density Phase-Retrieval-Assisted 3D reconstruction:
  - M0_canon    : baseline (lambda_perp = 1.00, lambda_z = 1.00)
  - Mp_lo/Mp_hi : pure equatorial waist scaling (lambda_perp = 0.87, 1.15)
  - Mz_lo/Mz_hi : pure longitudinal length scaling (lambda_z = 0.82, 1.22)
  - M_spheroid  : constant-volume waist-swelling / axial-shortening mode (lambda_perp = 1.10, lambda_z = 0.826)
  - M_byproduct : large spherical synthesis byproduct rejector
  - M_iso       : spherically averaged 1D shell null (zero anisotropy)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import polars as pl
from scipy.ndimage import affine_transform

REPO_DIR = Path(__file__).resolve().parents[2]
if str(REPO_DIR / "analysis/representative_3d_reconstruction") not in sys.path:
    sys.path.insert(0, str(REPO_DIR / "analysis/representative_3d_reconstruction"))

from spb_pipeline.config import DEFAULT_CONFIG, load_config  # noqa: E402
from spb_pipeline.db import open_databases  # noqa: E402


def scale_anisotropic_3d_volume(vol_3d: np.ndarray, scale_perp: float, scale_z: float) -> np.ndarray:
    """Scale real-space (x, y) by scale_perp and z by scale_z via I(q_perp, q_z) = I_0(s_perp * q_perp, s_z * q_z)."""
    n = vol_3d.shape[0]
    c = np.full(3, 0.5 * (n - 1.0), dtype=np.float64)
    mat = np.diag([float(scale_perp), float(scale_perp), float(scale_z)])
    offset = c - mat @ c
    scaled = affine_transform(vol_3d, mat, offset=offset, order=1, mode="nearest")
    return np.maximum(scaled, 0.0).astype(np.float32)


def parabolic_peak_log_scale(x_vals: np.ndarray, ll_3: np.ndarray, clip_lo: float, clip_hi: float) -> np.ndarray:
    """Fit exact 3-point parabola in log(scale) per frame and return clipped optimal log-scale shift."""
    V = np.column_stack([x_vals ** 2, x_vals, np.ones(3, dtype=np.float64)])
    coef = ll_3 @ np.linalg.inv(V).T
    a_par, b_par = coef[:, 0], coef[:, 1]
    fallback = np.where(ll_3[:, 2] > ll_3[:, 0], 0.75 * clip_hi, 0.75 * clip_lo)
    peak = np.where(
        a_par < -1e-5,
        np.clip(-b_par / (2.0 * np.minimum(a_par, -1e-5)), clip_lo, clip_hi),
        fallback,
    )
    return peak


def main() -> None:
    import cupy as cp
    import emcfile as ef
    import h5py
    import neoemc as ne
    import neoemc.cuda as nc
    import neoemc.cuda.model as nm
    from neoemc.latent import quats_to_matrix
    from select_highres_dataset import _score_model_gpu, _spherical_average_3d_volume

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates_parquet", type=Path)
    parser.add_argument("output_parquet", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sample-preset", choices=["bp30_100", "bp20_70"], required=True)
    parser.add_argument("--qdiv", type=int, default=8)
    args = parser.parse_args()

    t0 = time.monotonic()
    cfg = load_config(args.config)
    _, _, bin4_db = open_databases(cfg)
    det4 = ef.detector(cfg.reconstruction_detector_file)

    cand = pl.read_parquet(args.candidates_parquet)
    ref_h5 = cfg.reconstruction_dir / "neoemc_3d/sz16_highres_full_d5h_udpr_wideq480_ia_to_id5/reconstruction.h5"
    if not ref_h5.is_file():
        ref_h5 = cfg.reconstruction_dir / "neoemc_3d/sz16_rep1000_pr_optq375_ia_to_id5/reconstruction.h5"

    with h5py.File(ref_h5, "r") as fh:
        v_raw = fh["intensity"][:].astype(np.float32)
        v_coh = fh["intensity_pr_clean"][:].astype(np.float32)
        coord_scale = float(fh.attrs["coordinate_scale"])
    gas_3d = np.maximum(v_raw - v_coh, 0.0).astype(np.float32)

    # Calibrated physical baseline dimensions of SZ-16 D5h-UDPR template:
    # Au 30-100 canonical monomer: D0 = 29.6 nm, L0 = 67.6 nm (3D body)
    # Au 20-70 canonical monomer:  D0 = 31.4 nm (1.06x), L0 = 47.3 nm (0.70x)
    if args.sample_preset == "bp30_100":
        base_coh = v_coh
        d0_nm, l0_nm = 29.60, 67.60
        byprod_scale = 1.42
    else:
        base_coh = scale_anisotropic_3d_volume(v_coh, scale_perp=1.06, scale_z=0.70)
        d0_nm, l0_nm = 31.38, 47.32
        byprod_scale = 1.32

    m0_canon = (base_coh + gas_3d).astype(np.float32)
    mp_lo = (scale_anisotropic_3d_volume(base_coh, 0.87, 1.00) + gas_3d).astype(np.float32)
    mp_hi = (scale_anisotropic_3d_volume(base_coh, 1.15, 1.00) + gas_3d).astype(np.float32)
    mz_lo = (scale_anisotropic_3d_volume(base_coh, 1.00, 0.82) + gas_3d).astype(np.float32)
    mz_hi = (scale_anisotropic_3d_volume(base_coh, 1.00, 1.22) + gas_3d).astype(np.float32)
    m_spheroid = (scale_anisotropic_3d_volume(base_coh, 1.10, 0.826) + gas_3d).astype(np.float32)
    m_byprod = (scale_anisotropic_3d_volume(base_coh, byprod_scale, byprod_scale) + gas_3d).astype(np.float32)
    m_iso = (_spherical_average_3d_volume(base_coh) + gas_3d).astype(np.float32)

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

    pats = bin4_db.query(cand.select("frame_id"))[:, retained]
    data_h = ne.dataset([pats], [det_score], data_over_proc=False)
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

    print(
        f"[{args.sample_preset}] Scoring {cand.height:,} frames x {len(quats):,} rots x 8 3D models on GPU...",
        flush=True,
    )
    ll_0, rot_0, fl_0 = _score_model_gpu(m0_canon, env, init_fl, quats, beta=0.02, n_fl_passes=2)
    ll_plo, _, _ = _score_model_gpu(mp_lo, env, fl_0, quats, beta=0.02, n_fl_passes=1)
    ll_phi, _, _ = _score_model_gpu(mp_hi, env, fl_0, quats, beta=0.02, n_fl_passes=1)
    ll_zlo, _, _ = _score_model_gpu(mz_lo, env, fl_0, quats, beta=0.02, n_fl_passes=1)
    ll_zhi, _, _ = _score_model_gpu(mz_hi, env, fl_0, quats, beta=0.02, n_fl_passes=1)
    ll_sph, _, _ = _score_model_gpu(m_spheroid, env, fl_0, quats, beta=0.02, n_fl_passes=1)
    ll_byp, _, _ = _score_model_gpu(m_byprod, env, fl_0, quats, beta=0.02, n_fl_passes=1)
    ll_iso, _, _ = _score_model_gpu(m_iso, env, fl_0, quats, beta=0.02, n_fl_passes=1)

    u_lab = rots_mat[rot_0, 2, :]
    cz_3d = np.abs(u_lab[:, 2])
    phi_3d = np.degrees(np.arctan2(u_lab[:, 1], u_lab[:, 0])) % 180.0

    xp = np.log(np.array([0.87, 1.00, 1.15]))
    xz = np.log(np.array([0.82, 1.00, 1.22]))
    log_sp = parabolic_peak_log_scale(xp, np.column_stack([ll_plo, ll_0, ll_phi]) / ph_score[:, None], -0.24, 0.26)
    log_sz = parabolic_peak_log_scale(xz, np.column_stack([ll_zlo, ll_0, ll_zhi]) / ph_score[:, None], -0.32, 0.34)
    d_3d_nm = d0_nm * np.exp(log_sp)
    l_3d_nm = l0_nm * np.exp(log_sz)

    cz_bin_3d = np.clip(np.floor(cz_3d * 5.0).astype(np.int32), 0, 4)
    phi_bin_3d = np.clip(np.floor(phi_3d / 30.0).astype(np.int32), 0, 5)

    # Compute SZ-16 brightness- & detector-gap-debiased monomer fit residual from unpumped ground-state frames!
    ll_0_per_ph = ll_0 / ph_score
    off_mask = (~cand["pump_laser_on"].to_numpy()) & ((ll_0 - ll_byp) / ph_score >= 0.008)
    lph = np.log10(np.maximum(cand["ph_r31_300"].to_numpy(), 10.0))
    poly = np.polyfit(lph[off_mask], ll_0_per_ph[off_mask], deg=2)
    ll_res0 = ll_0_per_ph - np.polyval(poly, lph)

    scored = cand.with_columns(
        fluence_3d=pl.Series(fl_0 / fl_0.mean()),
        cos_theta_z_3d=pl.Series(cz_3d),
        phi_xy_3d_deg=pl.Series(phi_3d),
        cz_bin_3d=pl.Series(cz_bin_3d),
        phi_bin_3d=pl.Series(phi_bin_3d),
        D_3d_nm=pl.Series(d_3d_nm),
        L_3d_nm=pl.Series(l_3d_nm),
        AR_3d=pl.Series(l_3d_nm / np.maximum(d_3d_nm, 1e-6)),
        ll_canon_per_ph=pl.Series(ll_0_per_ph),
        aniso_ll_per_ph=pl.Series((ll_0 - ll_iso) / ph_score),
        vs_byproduct_ll_per_ph=pl.Series((ll_0 - ll_byp) / ph_score),
        spheroid_ll_gain_per_ph=pl.Series((ll_sph - ll_0) / ph_score),
        ll_res0=pl.Series(ll_res0),
    )

    cell_med = (
        scored.filter(~pl.col("pump_laser_on"))
        .group_by(["cz_bin_3d", "phi_bin_3d"])
        .agg(cell_med=pl.col("ll_res0").median())
    )
    scored = scored.join(cell_med, on=["cz_bin_3d", "phi_bin_3d"], how="left").with_columns(
        monomer_fit_resid=pl.col("ll_res0") - pl.col("cell_med").fill_null(0.0)
    ).drop(["ll_res0", "cell_med"])

    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    scored.write_parquet(args.output_parquet, compression="zstd", compression_level=3)
    print(
        f"[{args.sample_preset}] Wrote {scored.height:,} 8-model 3D-scored frames -> {args.output_parquet} "
        f"({time.monotonic() - t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
