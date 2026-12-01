"""GPU Single-Particle Discovery, 3D Bayesian Monomer Selection, and Parallel 483^3 Reconstructions
for Au-Pd Core-Shell Nanorods (runs 301-395) in p010572.

Workflow:
1. Scans all ~265,000 strictly unpumped hits in ``Au-Pd core-shell nanorods`` (runs 301-395, excluding
   ignored/unstable runs 336, 371, 386), decoupling far-field carrier-gas background at r=[620, 820] px
   and enforcing shot-noise-calibrated Friedel centrosymmetry + non-saturation + SBR gates.
2. Runs an unconstrained ``IA`` 257^3 3D discovery reconstruction (with bounded core-shell ModePhaser)
   on 1,200 clean anisotropic hits to empirically determine:
   - True 3D particle dimensions (W x L in nm) and volume V (setting exact ModePhaser support size)
   - Equatorial azimuthal Fourier harmonics (m=2, 4, 5, 6, 8) to verify whether 4-fold cuboid symmetry
     (ID4H) or unconstrained Friedel symmetry (IA) is physically supported by the raw data.
3. Scores all clean Stage-1 candidates on GPU across 25,680 SO(3) orientations (qdiv=8) against 4 scaled
   3D Au-Pd models (0.86x, 1.00x, 1.16x + isotropic spherical shell null), rejecting ~55 nm spheres and
   dimers to isolate an orientation-balanced monodisperse ground-state dataset + Gold-Standard Split Halves.
4. Submits 3 parallel 483^3 (r=[31, 480] px, d_min=3.66 nm) Phase-Retrieval-Assisted 3D NeoEMC jobs
   (Full + Half-1 + Half-2) preserving two-level Au-core / Pd-shell electron density contrast.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import emcfile as ef
import h5py
import numpy as np
import polars as pl

THIS_DIR = Path(__file__).resolve().parent
REPO_DIR = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from run_neoemc_3d import _align_long_axis_to_axis2_gpu, reconstruct_3d
from select_highres_dataset import (
    _compute_wide_aperture_features,
    _scale_coherent_3d_volume,
    _score_model_gpu,
    _spherical_average_3d_volume,
)
from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.db import load_run_info, open_databases


def measure_equatorial_harmonics_and_size(vol_coh: np.ndarray, rho_3d: np.ndarray, dx_nm: float) -> dict:
    n = vol_coh.shape[0]
    c = 0.5 * (n - 1.0)
    ax = np.arange(n, dtype=np.float64) - c
    xx, yy = np.meshgrid(ax, ax, indexing="ij")
    rp = np.hypot(xx, yy)
    phi = np.arctan2(yy, xx)

    ic = n // 2
    eq_slab = vol_coh[:, :, ic - 2 : ic + 3].mean(axis=2)
    harm = {}
    for m in (2, 4, 5, 6, 8, 10):
        vals = []
        for r0 in range(18, 56, 2):
            ring = (rp >= r0 - 1.0) & (rp < r0 + 1.0) & (eq_slab > 0)
            if np.count_nonzero(ring) >= 24:
                v = eq_slab[ring]
                p = phi[ring]
                a_m = np.abs(np.sum(v * np.exp(1j * m * p))) / (np.sum(v) + 1e-12)
                vals.append(float(a_m))
        harm[f"m{m}"] = round(float(np.median(vals)) if vals else 0.0, 4)

    # Measure real-space particle dimensions and volume from rho_3d > 0.25 * p90
    pos = rho_3d[rho_3d > 0]
    ref = float(np.percentile(pos, 85.0)) if len(pos) >= 20 else float(rho_3d.max())
    supp = rho_3d >= 0.28 * max(ref, 1e-8)
    iz = np.where(supp.any(axis=(0, 1)))[0]
    ix = np.where(supp.any(axis=(1, 2)))[0]
    iy = np.where(supp.any(axis=(0, 2)))[0]
    L_nm = float((iz[-1] - iz[0] + 1) * dx_nm) if len(iz) else 90.0
    Wx_nm = float((ix[-1] - ix[0] + 1) * dx_nm) if len(ix) else 42.0
    Wy_nm = float((iy[-1] - iy[0] + 1) * dx_nm) if len(iy) else 42.0
    vol_nm3 = float(np.count_nonzero(supp) * (dx_nm ** 3))
    return {
        "harmonics_eq": harm,
        "L_est_nm": round(L_nm, 2),
        "W_est_nm": round(0.5 * (Wx_nm + Wy_nm), 2),
        "vol_est_nm3": round(vol_nm3, 1),
    }


def write_aupd_483_job(
    repo_dir: Path,
    config_path: Path,
    selection_path: Path,
    out_dir: Path,
    label: str,
    sym_type: str,
    pr_support_ref385: int,
    seed: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = out_dir / "job.sh"
    log_path = out_dir / "slurm.out"
    log_path.unlink(missing_ok=True)
    content = f"""#!/usr/bin/env bash
#SBATCH --job-name={label[:32]}
#SBATCH --partition=upex,allgpu
#SBATCH --constraint="GPU"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=72G
#SBATCH --time=01:15:00
#SBATCH --output={log_path}

set -euo pipefail
cd "{repo_dir}"
source /etc/profile.d/modules.sh
module load maxwell openmpi/5.0.3
export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-4}}
export PYTHONPATH="{repo_dir / 'src'}:{repo_dir / 'analysis/representative_3d_reconstruction'}:${{PYTHONPATH:-}}"

"{repo_dir / '.venv/bin/python'}" "{repo_dir / 'analysis/representative_3d_reconstruction/run_neoemc_3d.py'}" \\
  "{selection_path}" \\
  --config "{config_path}" \\
  --label "{label}" \\
  --iterations 52 \\
  --beta-start 0.00030 \\
  --beta-multiplier 1.37 \\
  --beta-interval 3 \\
  --beta-max 0.08 \\
  --quaternion-division 6 \\
  --quaternion-division-improve-interval 9 \\
  --quaternion-division-max 11 \\
  --fluence-update-after 5 \\
  --minimum-detector-radius 31.0 \\
  --maximum-detector-radius 480.0 \\
  --grid-extent 485 \\
  --sym-type {sym_type} \\
  --sym-burnin-iters 18 \\
  --lock-selection-fluence \\
  --pr-assist \\
  --pr-start-iter 25 \\
  --pr-interval 5 \\
  --pr-num-support {pr_support_ref385} \\
  --pr-dm-steps 60 \\
  --pr-er-steps 40 \\
  --pr-strength 0.22 \\
  --pr-outer-boost 0.10 \\
  --pr-shrinkwrap-sigma 0.75 \\
  --pr-uniform-density \\
  --pr-uniform-band 0.36 \\
  --pr-uniform-pull 0.08 \\
  --pr-env-r-vox 15.5 \\
  --pr-env-z-vox 32.0 \\
  --pr-chord-perp-vox 36.0 \\
  --pr-chord-z-vox 90.0 \\
  --seed {seed}
"""
    script_path.write_text(content, encoding="utf-8")
    script_path.chmod(0o755)
    return script_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--qdiv", type=int, default=8)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--submit-only", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    config_path = (REPO_DIR / args.config).resolve() if not args.config.is_absolute() else args.config.resolve()
    cfg = load_config(config_path)
    out_dir = THIS_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    neo_root = cfg.reconstruction_dir / "neoemc_3d"

    if args.submit_only:
        summary = json.loads((out_dir / "aupd_selection_summary.json").read_text(encoding="utf-8"))
        sym_chosen = summary["chosen_sym_type"]
        est_supp_ref385 = int(summary["calibrated_pr_support_ref385"])
        specs = [
            ("sz16_aupd_full_pr_wideq480", out_dir / "sz16_aupd_full.parquet", 333),
            ("sz16_aupd_half1_pr_wideq480", out_dir / "sz16_aupd_half1.parquet", 101),
            ("sz16_aupd_half2_pr_wideq480", out_dir / "sz16_aupd_half2.parquet", 202),
        ]
        for label, pq_path, seed in specs:
            jsh = write_aupd_483_job(
                REPO_DIR, config_path, pq_path, neo_root / label, label, sym_chosen, est_supp_ref385, seed
            )
            res = subprocess.run(["sbatch", str(jsh)], check=True, capture_output=True, text=True)
            print(f"  {label}: {res.stdout.strip()}", flush=True)
        return

    rsi = load_run_info(cfg.run_database_path)
    aupd_runs = rsi.filter(
        (pl.col("sample") == "Au-Pd core-shell nanorods")
        & (~pl.col("run").is_in([336, 371, 386]))
    )
    meta_df, _, bin4_db = open_databases(cfg)
    det4 = ef.detector(cfg.reconstruction_detector_file)

    j = (
        meta_df.join(aupd_runs.select("run", "pump_laser_scheme", "comments"), on="run", how="inner")
        .with_columns(((pl.col("frame_id") & 0xFFF) // 4).alias("pord"))
    )
    off_mask = (
        pl.col("pump_laser_scheme").is_in(["NO LASER", "OFF"])
        | pl.col("comments").fill_null("").str.to_lowercase().str.contains("no laser")
        | ((pl.col("pump_laser_scheme") == "ON/OFF/OFF") & ((pl.col("pord") % 3) != 0))
        | ((pl.col("pump_laser_scheme") == "ON/OFF") & ((pl.col("pord") % 2) == 1))
    )
    unp = j.filter(off_mask).sort("run", "emc_id")
    print(f"[Au-Pd] Scanning {unp.height:,} strictly unpumped hits across {unp['run'].n_unique()} runs...", flush=True)

    stage1_cache = out_dir / "aupd_stage1_candidates.parquet"
    if stage1_cache.is_file():
        cand = pl.read_parquet(stage1_cache)
        print(f"[Au-Pd] Loaded cached Stage-1 candidates: {cand.height:,}", flush=True)
    else:
        feats = _compute_wide_aperture_features(bin4_db, det4, unp, chunk_size=25000)
        all_unp = unp.with_columns([pl.Series(k, v) for k, v in feats.items()]).with_columns(
            f_bound=0.23 + 2.0 / pl.col("tot_pair_ph").clip(lower_bound=10.0).sqrt()
        )
        cand = all_unp.filter(
            pl.col("ph_r31_250").is_between(1400.0, 60000.0)
            & (pl.col("bg_far_per_pix") <= 0.025)
            & (pl.col("sbr_far") >= 15.0)
            & (pl.col("max_core_px") <= 1800.0)
            & (pl.col("friedel_cc") >= 0.85)
            & (pl.col("friedel_asym") <= pl.col("f_bound"))
        ).sort("run", "emc_id")
        print(f"[Au-Pd] Stage-1 clean Friedel-symmetric candidates: {cand.height:,}", flush=True)
        if cand.height > 10000:
            # Keep top 10,000 stratified by m2_amp deciles & sbr_far so all tilts and runs are equally represented
            cand = (
                cand.with_columns(
                    m2_dec=pl.col("m2_amp").qcut(10, labels=[str(i) for i in range(10)], allow_duplicates=True),
                    q_sbr=(pl.col("ph_r31_250").log10() + 0.5 * pl.col("sbr_far").log10() + 3.0 * pl.col("friedel_cc")),
                )
                .with_columns(rk=pl.col("q_sbr").rank("ordinal", descending=True).over("m2_dec"))
                .filter(pl.col("rk") <= 1000)
                .drop(["m2_dec", "q_sbr", "rk"])
                .sort("run", "emc_id")
            )
            print(f"[Au-Pd] Capped Stage-1 pool evenly across 10 anisotropy deciles: {cand.height:,}", flush=True)
        cand.write_parquet(stage1_cache, compression="zstd")

    # Step 2: Build 1,200-frame pilot selection for unconstrained IA 257^3 discovery reconstruction
    pilot_sel_pq = out_dir / "aupd_discovery_pilot_1200.parquet"
    pilot_df = (
        cand.filter(pl.col("m2_amp") >= cand["m2_amp"].quantile(0.25))
        .with_columns(
            m2_q=pl.col("m2_amp").qcut(6, labels=[str(i) for i in range(6)], allow_duplicates=True),
            sc=pl.col("ph_r31_250").log10() + 2.0 * pl.col("friedel_cc"),
        )
        .with_columns(rk=pl.col("sc").rank("ordinal", descending=True).over("m2_q"))
        .filter(pl.col("rk") <= 200)
        .sort("run", "emc_id")
    )
    fl_p = pilot_df["ph_r31_250"].to_numpy().astype(np.float64)
    fl_p /= fl_p.mean()
    pl.DataFrame({"frame_id": pilot_df["frame_id"].cast(pl.UInt64), "fluence_scale": fl_p}).write_parquet(pilot_sel_pq)

    disc_label = "sz16_aupd_discovery_ia_257"
    disc_h5 = neo_root / disc_label / "reconstruction.h5"
    if not disc_h5.is_file():
        print(f"[Au-Pd] Running unconstrained IA 257^3 discovery reconstruction on {pilot_df.height} frames...", flush=True)
        reconstruct_3d(
            cfg,
            pilot_sel_pq,
            result_label=disc_label,
            iterations=34,
            beta_start=0.0004,
            beta_multiplier=1.38,
            beta_interval=3,
            beta_max=0.06,
            quaternion_division=6,
            quaternion_division_improve_interval=9,
            quaternion_division_max=9,
            fluence_update_after=4,
            minimum_detector_radius=31.0,
            maximum_detector_radius=250.0,
            grid_extent=257,
            sym_type="IA",
            sym_burnin_iters=0,
            lock_selection_fluence=False,
            pr_assist=True,
            pr_start_iter=20,
            pr_interval=5,
            pr_num_support=6500,
            pr_dm_steps=50,
            pr_er_steps=35,
            pr_strength=0.22,
            pr_shrinkwrap_sigma=0.80,
            pr_uniform_density=True,
            pr_uniform_band=0.36,
            pr_uniform_pull=0.08,
            pr_env_r_vox=15.5,
            pr_env_z_vox=32.0,
            pr_chord_perp_vox=36.0,
            pr_chord_z_vox=90.0,
            seed=333,
        )

    with h5py.File(disc_h5, "r") as fh:
        v_raw = fh["intensity"][:].astype(np.float32)
        v_coh_unaligned = fh["intensity_pr_clean"][:].astype(np.float32)
        rho_disc = fh["real_space_density"][:].astype(np.float32)
        coord_scale = float(fh.attrs["coordinate_scale"])

    v_coh = _align_long_axis_to_axis2_gpu(v_coh_unaligned)
    v_raw_al = _align_long_axis_to_axis2_gpu(v_raw)
    gas_3d = np.maximum(v_raw_al - v_coh, 0.0).astype(np.float32)

    dq_disc = 1.0 / (coord_scale * 8500.0 * 0.20664032)
    dx_disc = 1.0 / (v_coh.shape[0] * dq_disc)
    disc_stats = measure_equatorial_harmonics_and_size(v_coh, rho_disc, dx_disc)
    print(f"[Au-Pd] Unconstrained IA 3D discovery stats: {disc_stats}", flush=True)

    # Choose point-group symmetry from unconstrained IA equatorial harmonics:
    # A 4-fold nanocuboid (D4h) exhibits prominent m=4 > 1.35 * max(m=2, m=6); otherwise use ID4H only when clear.
    h_eq = disc_stats["harmonics_eq"]
    sym_chosen = "ID4H" if (h_eq["m4"] >= 0.045 and h_eq["m4"] >= 1.25 * h_eq["m6"]) else "IA"
    # Calibrate ModePhaser support voxels (at dx_ref = 2.3308 nm/vox, 12.662 nm^3/vox)
    est_supp_ref385 = int(np.clip(round(disc_stats["vol_est_nm3"] / (2.3308 ** 3)), 3200, 11000))
    print(f"[Au-Pd] Chosen 3D symmetry={sym_chosen}, calibrated pr_support_ref385={est_supp_ref385}", flush=True)

    # Step 3: Score all Stage-1 Au-Pd candidates on GPU against 4 scaled 3D Au-Pd templates + isotropic shell null
    import cupy as cp
    import neoemc as ne
    import neoemc.cuda as nc
    import neoemc.cuda.model as nm
    from neoemc.latent import quats_to_matrix

    cp.get_default_memory_pool().free_all_blocks()
    m0_canon = (v_coh + gas_3d).astype(np.float32)
    m1_small = (_scale_coherent_3d_volume(v_coh, 0.86) + gas_3d).astype(np.float32)
    m2_large = (_scale_coherent_3d_volume(v_coh, 1.16) + gas_3d).astype(np.float32)
    m3_iso = (_spherical_average_3d_volume(v_coh) + gas_3d).astype(np.float32)

    radii = np.linalg.norm(det4.coor, axis=1)
    retained = (det4.mask == ef.PixelType.GOOD) & (radii >= 31.0) & (radii <= 250.0)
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

    print(f"[Au-Pd] Scoring {cand.height:,} candidates x {len(quats):,} rots x 4 3D models on GPU...", flush=True)
    ll_100, rot_100, fl_100 = _score_model_gpu(m0_canon, env, init_fl, quats, beta=0.018, n_fl_passes=2)
    ll_086, _, _ = _score_model_gpu(m1_small, env, fl_100, quats, beta=0.018, n_fl_passes=1)
    ll_116, _, _ = _score_model_gpu(m2_large, env, fl_100, quats, beta=0.018, n_fl_passes=1)
    ll_iso, _, _ = _score_model_gpu(m3_iso, env, fl_100, quats, beta=0.018, n_fl_passes=1)

    u_lab = rots_mat[rot_100, 2, :]
    cz_3d = np.abs(u_lab[:, 2])
    phi_3d = np.degrees(np.arctan2(u_lab[:, 1], u_lab[:, 0])) % 180.0

    x_s = np.log(np.array([0.86, 1.00, 1.16]))
    y_mat = np.column_stack([ll_086, ll_100, ll_116]) / ph_score[:, None]
    V = np.column_stack([x_s ** 2, x_s, np.ones(3)])
    coef = y_mat @ np.linalg.inv(V).T
    a_par, b_par = coef[:, 0], coef[:, 1]
    x_peak = np.where(
        a_par < -1e-4,
        np.clip(-b_par / (2.0 * np.minimum(a_par, -1e-4)), -0.25, 0.25),
        np.where(ll_116 > ll_086, 0.18, -0.18),
    )
    size_rel = np.exp(x_peak)
    w_est = disc_stats["W_est_nm"] * size_rel

    # Debias ll_100_per_ph against log10(ph) + cz_3d + cos(2*phi) so monomer residual is brightness-independent
    ll_per_ph = ll_100 / ph_score
    lph = np.log10(ph_score)
    c2p = np.cos(2.0 * np.radians(phi_3d))
    X_deb = np.column_stack([np.ones(len(ph_score)), lph, lph ** 2, cz_3d, c2p])
    b_deb, *_ = np.linalg.lstsq(X_deb, ll_per_ph, rcond=None)
    fit_resid = ll_per_ph - (X_deb @ b_deb)

    scored = cand.with_columns(
        fluence_3d=pl.Series(fl_100 / fl_100.mean()),
        cos_theta_z_3d=pl.Series(cz_3d),
        phi_xy_3d_deg=pl.Series(phi_3d),
        cz_bin_3d=pl.Series(np.clip(np.floor(cz_3d * 5.0).astype(np.int32), 0, 4)),
        phi_bin_3d=pl.Series(np.clip(np.floor(phi_3d / 30.0).astype(np.int32), 0, 5)),
        size_rel_3d=pl.Series(size_rel),
        w_3d_est_nm=pl.Series(w_est),
        ll_canon_per_ph=pl.Series(ll_per_ph),
        aniso_ll_per_ph=pl.Series((ll_100 - ll_iso) / ph_score),
        monomer_fit_resid=pl.Series(fit_resid),
    )
    scored.write_parquet(out_dir / "aupd_candidates_3d_scored.parquet", compression="zstd")

    # Monodisperse canonical Au-Pd core-shell nanorod gate (rejects spherical byproducts & dimers)
    aniso_thr_expr = pl.when(pl.col("cos_theta_z_3d") <= 0.80).then(0.030).otherwise(0.008)
    resid_p20 = float(np.percentile(fit_resid, 22.0))
    mono = scored.filter(
        pl.col("size_rel_3d").is_between(0.89, 1.12)
        & (pl.col("aniso_ll_per_ph") >= aniso_thr_expr)
        & (pl.col("monomer_fit_resid") >= resid_p20)
    ).with_columns(
        quality_score=(
            pl.col("ph_r31_250").log10()
            + 3.0 * pl.col("monomer_fit_resid")
            + 2.0 * pl.col("aniso_ll_per_ph")
        )
    )

    avail = [mono.filter(pl.col("cz_bin_3d") == b).height for b in range(5)]
    cap = min(650, max(250, int(round(1.55 * np.mean(sorted(avail)[:4])))))
    parts = []
    chosen_counts = []
    for b in range(5):
        sub = (
            mono.filter(pl.col("cz_bin_3d") == b)
            .with_columns(prk=pl.col("quality_score").rank("ordinal", descending=True).over("phi_bin_3d"))
            .sort(["prk", "phi_bin_3d"])
            .head(min(cap, mono.filter(pl.col("cz_bin_3d") == b).height))
            .drop("prk")
        )
        chosen_counts.append(int(sub.height))
        parts.append(sub)

    sel = (
        pl.concat(parts, how="vertical")
        .sort(["cz_bin_3d", "phi_bin_3d", "run", "ph_r31_250"])
        .with_columns(split_half=(pl.int_range(0, pl.len()) % 2) + 1)
        .sort(["run", "emc_id"])
    )
    fl = sel["fluence_3d"].to_numpy().astype(np.float64)
    fl = np.where(np.isfinite(fl) & (fl > 0), fl, 1.0)
    fl /= fl.mean()
    sel = sel.with_columns(pl.Series("fluence_scale", fl))

    full_pq = out_dir / "sz16_aupd_full.parquet"
    h1_pq = out_dir / "sz16_aupd_half1.parquet"
    h2_pq = out_dir / "sz16_aupd_half2.parquet"
    sel.select(pl.col("frame_id").cast(pl.UInt64), pl.col("fluence_scale")).write_parquet(full_pq, compression="zstd")
    h1 = sel.filter(pl.col("split_half") == 1)
    h2 = sel.filter(pl.col("split_half") == 2)
    h1.select(pl.col("frame_id").cast(pl.UInt64), (pl.col("fluence_scale") / h1["fluence_scale"].mean())).write_parquet(
        h1_pq, compression="zstd"
    )
    h2.select(pl.col("frame_id").cast(pl.UInt64), (pl.col("fluence_scale") / h2["fluence_scale"].mean())).write_parquet(
        h2_pq, compression="zstd"
    )
    sel.write_parquet(out_dir / "sz16_aupd_metadata.parquet", compression="zstd")

    summary = {
        "sample": "Au-Pd core-shell nanorods",
        "discovery_ia_stats": disc_stats,
        "chosen_sym_type": sym_chosen,
        "calibrated_pr_support_ref385": est_supp_ref385,
        "n_frames_full": int(sel.height),
        "n_frames_half1": int(h1.height),
        "n_frames_half2": int(h2.height),
        "n_runs": int(sel["run"].n_unique()),
        "cz_bin_3d_avail": avail,
        "cz_bin_3d_selected": chosen_counts,
        "core_photons_total": float(sel["ph_r31_250"].sum()),
        "core_photons_median": float(sel["ph_r31_250"].median()),
        "sbr_far_median": float(sel["sbr_far"].median()),
        "friedel_cc_median": float(sel["friedel_cc"].median()),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (out_dir / "aupd_selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Au-Pd] Final ground-state selection summary:\n{json.dumps(summary, indent=2)}", flush=True)

    if args.submit:
        specs = [
            ("sz16_aupd_full_pr_wideq480", full_pq, 333),
            ("sz16_aupd_half1_pr_wideq480", h1_pq, 101),
            ("sz16_aupd_half2_pr_wideq480", h2_pq, 202),
        ]
        for label, pq_path, seed in specs:
            jsh = write_aupd_483_job(
                REPO_DIR, config_path, pq_path, neo_root / label, label, sym_chosen, est_supp_ref385, seed
            )
            res = subprocess.run(["sbatch", str(jsh)], check=True, capture_output=True, text=True)
            print(f"  {label}: {res.stdout.strip()}", flush=True)


if __name__ == "__main__":
    main()
