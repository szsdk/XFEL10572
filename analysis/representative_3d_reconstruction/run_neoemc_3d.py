"""Convergence-tracked, fluence-aware 3D NeoEMC reconstruction script for SZ-16.

Supports both unconstrained Friedel symmetry (``IA``) and positivity-preserving
GPU five-fold bipyramid symmetries:
- ``IC5``  (10-fold: C5 about axis 2 + Friedel inversion)
- ``ID5``  (20-fold: D5 pentagonal dihedral + Friedel inversion)
- ``ID5H`` (40-fold: D5h pentagonal bipyramid mirror + Friedel = D10h Laue group)

Optionally supports ``--sym-burnin-iters K`` (two-stage ``IA -> ID5`` refinement):
runs unconstrained ``IA`` for the first ``K`` low-beta iterations so the oblate
equatorial core forms without fixed-axis trapping, aligns the principal long axis
onto the symmetry axis (array axis 2), and enforces five-fold symmetry thereafter.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import tempfile
import time

import h5py
import numpy as np
import polars as pl

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config
from spb_pipeline.db import open_databases


def _load_selection(selection_path: Path) -> tuple[pl.DataFrame, np.ndarray]:
    assignments = pl.read_parquet(selection_path)
    id_col = "hit_id" if "hit_id" in assignments.columns else "frame_id"
    if id_col not in assignments.columns:
        raise ValueError(f"{selection_path} must contain 'hit_id' or 'frame_id'")
    frames = assignments.select(pl.col(id_col).cast(pl.UInt64).alias("frame_id"))
    if frames["frame_id"].n_unique() != frames.height:
        raise ValueError(f"{selection_path} contains duplicate frame_id values")
    if "fluence_scale" in assignments.columns:
        fl = assignments["fluence_scale"].to_numpy().astype(np.float64)
        fl = np.where(np.isfinite(fl) & (fl > 0), fl, 1.0)
    else:
        fl = np.ones(frames.height, dtype=np.float64)
    return frames, fl / fl.mean()


def _atomic_write_h5(
    output: Path,
    *,
    intensity: np.ndarray,
    weight: np.ndarray,
    frame_ids: np.ndarray,
    initial_fluence: np.ndarray,
    final_fluence: np.ndarray,
    attrs: dict,
    extra_datasets: dict[str, np.ndarray] | None = None,
) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output.stem}_", suffix=".h5", dir=output.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with h5py.File(tmp, "w") as handle:
            handle.create_dataset("intensity", data=intensity.astype("f4"), shuffle=True, compression="gzip", compression_opts=3)
            handle.create_dataset("weight", data=weight.astype("f4"), shuffle=True, compression="gzip", compression_opts=3)
            handle.create_dataset("frame_id", data=frame_ids)
            handle.create_dataset("fluence_initial", data=initial_fluence.astype("f4"))
            handle.create_dataset("fluence_final", data=final_fluence.astype("f4"))
            if extra_datasets:
                for ds_name, ds_val in extra_datasets.items():
                    handle.create_dataset(
                        ds_name, data=ds_val.astype("f4"), shuffle=True, compression="gzip", compression_opts=3
                    )
            for key, value in attrs.items():
                handle.attrs[key] = value
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)


def _align_long_axis_to_axis2_gpu(inten_np: np.ndarray) -> np.ndarray:
    """Align minimum-variance eigenvector (real-space long axis) of oblate core onto array axis 2."""
    from scipy.ndimage import affine_transform

    n = inten_np.shape[0]
    c = 0.5 * (n - 1.0)
    i0, i1, i2 = np.indices(inten_np.shape, dtype=np.float64) - c
    rr = np.sqrt(i0 * i0 + i1 * i1 + i2 * i2)
    shell = (rr >= 17.0) & (rr <= 48.0) & (inten_np > 0)
    vals = inten_np[shell].astype(np.float64)
    w = np.clip(vals - np.percentile(vals, 50.0), 0.0, None)
    pts = np.column_stack([i0[shell], i1[shell], i2[shell]])
    quad = (pts * w[:, None]).T @ pts / (w.sum() + 1e-12)
    _, eigvecs = np.linalg.eigh(quad)
    u_long = eigvecs[:, 0]
    if u_long[2] < 0:
        u_long = -u_long
    e1 = eigvecs[:, 2]
    e2 = np.cross(u_long, e1)
    e2 /= np.linalg.norm(e2) + 1e-12
    e1 = np.cross(e2, u_long)
    # Lock in-plane azimuth around u_long to the dominant m=4 equatorial harmonic so 4-fold cuboid
    # facet streaks land directly on array axes 0 and 1 (harmless pure z-rotation for 5-fold / IA).
    x1 = pts @ e1
    x2 = pts @ e2
    xz = pts @ u_long
    eq_ring = (np.abs(xz) <= 6.0) & (np.hypot(x1, x2) >= 18.0)
    if np.count_nonzero(eq_ring) >= 40:
        phi_eq = np.arctan2(x2[eq_ring], x1[eq_ring])
        c4 = float(np.sum(vals[eq_ring] * np.cos(4.0 * phi_eq)))
        s4 = float(np.sum(vals[eq_ring] * np.sin(4.0 * phi_eq)))
        if abs(c4) + abs(s4) > 1e-12:
            phi0 = 0.25 * np.arctan2(s4, c4)
            ca, sa = float(np.cos(phi0)), float(np.sin(phi0))
            e1_new = ca * e1 + sa * e2
            e2_new = -sa * e1 + ca * e2
            e1, e2 = e1_new, e2_new
    # Columns map output (e1, e2, u_long_on_axis2) -> input (i0, i1, i2)
    rot_mat = np.column_stack([e1, e2, u_long])
    if np.linalg.det(rot_mat) < 0:
        rot_mat[:, 1] = -rot_mat[:, 1]
    offset = np.full(3, c) - rot_mat @ np.full(3, c)
    aligned = affine_transform(inten_np, rot_mat, offset=offset, order=1, mode="constant", cval=0.0)
    return np.clip(aligned, 0.0, None).astype(np.float32)


def _gpu_symmetrize_and_divide(
    num_cp,
    den_cp,
    sym_type: str,
    rot_mats_cp: list,
    offsets_cp: list,
) -> tuple[np.ndarray, np.ndarray]:
    """Positivity-preserving trilinear GPU symmetrization of numerator and weight before division."""
    import cupy as cp
    from cupyx.scipy.ndimage import affine_transform as cu_affine_transform

    if sym_type == "IA":
        num_sym = 0.5 * (num_cp + num_cp[::-1, ::-1, ::-1])
        den_sym = 0.5 * (den_cp + den_cp[::-1, ::-1, ::-1])
    elif sym_type in ("IC4", "ID4", "ID4H", "IC5", "ID5", "ID5H"):
        num_acc = cp.zeros_like(num_cp)
        den_acc = cp.zeros_like(den_cp)
        for rm, off in zip(rot_mats_cp, offsets_cp):
            num_acc += cu_affine_transform(num_cp, rm, offset=off, order=1, mode="constant", cval=0.0)
            den_acc += cu_affine_transform(den_cp, rm, offset=off, order=1, mode="constant", cval=0.0)
        inv_k = 1.0 / float(len(rot_mats_cp))
        num_sym = num_acc * inv_k
        den_sym = den_acc * inv_k
        # Friedel space inversion I: q -> -q
        num_sym = 0.5 * (num_sym + num_sym[::-1, ::-1, ::-1])
        den_sym = 0.5 * (den_sym + den_sym[::-1, ::-1, ::-1])
        if sym_type in ("ID4H", "ID5H"):
            # Additional horizontal mirror plane z -> -z of a canonical D4h/D5h prism/bipyramid
            num_sym = 0.5 * (num_sym + num_sym[:, :, ::-1])
            den_sym = 0.5 * (den_sym + den_sym[:, :, ::-1])
    else:
        raise ValueError(f"Unsupported sym_type: {sym_type}")

    num_np = np.clip(cp.asnumpy(num_sym), 0.0, None)
    den_np = np.clip(cp.asnumpy(den_sym), 0.0, None)
    out = np.zeros_like(num_np)
    pos_w = den_np[den_np > 0]
    w_floor = float(1e-6 * np.median(pos_w)) if len(pos_w) else 0.0
    np.divide(num_np, den_np, out=out, where=den_np > max(w_floor, 1e-12))
    return out, den_np


def reconstruct_3d(
    config: PipelineConfig,
    selection_path: Path,
    *,
    result_label: str,
    iterations: int = 60,
    beta_start: float = 0.0005,
    beta_multiplier: float = 1.30,
    beta_interval: int = 3,
    beta_max: float = 0.08,
    quaternion_division: int = 6,
    quaternion_division_improve_interval: int = 9,
    quaternion_division_max: int = 12,
    fluence_update_after: int = 5,
    minimum_detector_radius: float = 31.0,
    maximum_detector_radius: float = 250.0,
    grid_extent: int = 257,
    sym_type: str = "IA",
    sym_burnin_iters: int = 0,
    lock_selection_fluence: bool = False,
    pr_assist: bool = False,
    pr_start_iter: int = 25,
    pr_interval: int = 5,
    pr_num_support: int = 1500,
    pr_dm_steps: int = 60,
    pr_er_steps: int = 40,
    pr_strength: float = 0.22,
    pr_shrinkwrap_sigma: float = 1.1,
    pr_uniform_density: bool = False,
    pr_uniform_band: float = 0.10,
    pr_uniform_pull: float = 0.75,
    pr_outer_boost: float = 0.0,
    pr_env_r_vox: float = 10.2,
    pr_env_z_vox: float = 24.0,
    pr_chord_perp_vox: float = 29.0,
    pr_chord_z_vox: float = 74.0,
    seed: int = 333,
) -> Path:
    import cupy as cp
    import emcfile
    from mpi4py import MPI
    import neoemc as ne
    import neoemc.cuda as nc
    import neoemc.cuda.model as nm
    from neoemc.latent import quats_to_matrix
    from neoemc.math import sym_group_quat

    detector_path = config.reconstruction_detector_file
    if detector_path is None or not detector_path.is_file():
        raise FileNotFoundError(f"Missing reconstruction detector: {detector_path}")

    selection_path = Path(selection_path).resolve()
    frames, sel_fluence = _load_selection(selection_path)
    _, _, bin4_db = open_databases(config)
    patterns = bin4_db.query(frames.select("frame_id"))
    source_detector = emcfile.detector(detector_path)

    radii = np.linalg.norm(source_detector.coor, axis=1)
    retained_pixels = (
        (source_detector.mask == emcfile.PixelType.GOOD)
        & (radii >= minimum_detector_radius)
        & (radii <= maximum_detector_radius)
    )
    cropped = source_detector[retained_pixels]
    transverse_extent = float(np.abs(cropped.coor[:, :2]).max())
    coordinate_scale = (grid_extent - 4) / (2.0 * transverse_extent)
    detector = emcfile.Detector(
        cropped.coor * coordinate_scale,
        cropped.factor,
        cropped.mask,
        cropped.detd * coordinate_scale,
        cropped.ewald_rad * coordinate_scale,
    )
    patterns = patterns[:, retained_pixels]

    output_dir = config.reconstruction_dir / "neoemc_3d" / result_label
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "reconstruction.h5"
    history_csv = output_dir / "convergence.csv"
    snapshot = output_dir / "selection.parquet"
    if not snapshot.exists():
        pl.DataFrame({"hit_id": frames["frame_id"], "fluence_scale": sel_fluence}).write_parquet(
            snapshot, compression="zstd", compression_level=3
        )

    data_h = ne.dataset([patterns], [detector], data_over_proc=False)
    photon_counts_np = np.asarray(data_h[0].patterns.sum(axis=1), dtype=np.float64).ravel()
    if lock_selection_fluence:
        initial_fluence = sel_fluence.copy()
        initial_fluence /= initial_fluence.mean()
    else:
        initial_fluence = np.maximum(photon_counts_np, 1.0)
        initial_fluence /= initial_fluence.mean()

    env = ne.misc.DotDict()
    env.data_h = data_h
    env.data = nc.to_cuda(data_h)
    env.res_stg = ne.rescaling_fluence([initial_fluence.copy()], data_over_proc=False)
    env.para = ne.misc.DotDict(beta_imporve=beta_multiplier, update_res=False)
    env.res_updater_type = nm.UpdateRescalingFactor
    env.data_lpd = ne.photon_dataset.get_expand_dataset(env.data)
    env.photon_counts = [cp.asarray(np.maximum(photon_counts_np, 1.0), dtype=cp.float32)]

    rng = np.random.default_rng(seed)
    den_size = detector.den_size
    init_inten = rng.random((den_size, den_size, den_size), dtype=np.float32) * 0.1 + 1.0
    model = nm.Poisson(
        init_inten,
        env.res_stg,
        beta=beta_start,
        sym_type="IA",
        store_weight=True,
    )
    models = [model]
    comm = MPI.COMM_WORLD
    frame_ids = frames["frame_id"].to_numpy()

    c = (den_size - 1) / 2.0
    c_vec = np.full(3, c, dtype=np.float64)
    rot_mats_cp: list = []
    offsets_cp: list = []
    if sym_type in ("IC4", "ID4", "ID4H", "IC5", "ID5", "ID5H"):
        if sym_type == "ID5H":
            base_group = "ID5"
        elif sym_type == "ID4H":
            base_group = "ID4"
        else:
            base_group = sym_type
        rots_np = quats_to_matrix(sym_group_quat(base_group, double_cover=False))
        for rm in rots_np:
            rot_mats_cp.append(cp.asarray(rm, dtype=cp.float32))
            offsets_cp.append(cp.asarray(c_vec - rm @ c_vec, dtype=cp.float32))

    zz, yy, xx = np.indices((den_size, den_size, den_size), dtype=np.float32) - c
    rr_vox = np.sqrt(xx * xx + yy * yy + zz * zz)
    mid_shell = (rr_vox >= 25.0) & (rr_vox <= 75.0)
    r_min_vox = float(minimum_detector_radius * coordinate_scale)
    r_max_vox = float(min(maximum_detector_radius * coordinate_scale, c - 0.5))

    if pr_assist:
        import sys
        this_dir = str(Path(__file__).resolve().parent)
        if this_dir not in sys.path:
            sys.path.insert(0, this_dir)
        from pr_assist import (
            match_radial_power_measured,
            patterson_support_filter_gpu,
            proximal_pr_blend,
            run_gpu_mode_phaser,
            separate_coherent_and_gas_np,
        )

    prev_inten: np.ndarray | None = None
    last_good_inten = init_inten.copy()
    last_good_weight = np.ones_like(init_inten)
    last_good_fluence = initial_fluence.copy()
    rho_state_cp = None
    last_pr_clean: np.ndarray | None = None
    last_emc_coherent: np.ndarray | None = None
    last_rho_np: np.ndarray | None = None
    history_rows: list[dict] = []

    for iteration in range(iterations):
        t_iter = time.monotonic()
        # At the transition from IA burn-in, rotate the spontaneous oblate core onto axis 2!
        if sym_burnin_iters > 0 and iteration == sym_burnin_iters:
            print(f"Aligning spontaneous IA core long axis onto symmetry axis 2 before {sym_type} refinement...", flush=True)
            model.inten_ = _align_long_axis_to_axis2_gpu(np.asarray(model.inten_, dtype=np.float32))
            prev_inten = None

        active_sym = "IA" if iteration < sym_burnin_iters else sym_type

        qdiv = min(
            quaternion_division + (iteration // quaternion_division_improve_interval),
            quaternion_division_max,
        )
        quats = ne.cell600_quats(qdiv)
        env.latent = [quats]

        if iteration > 0 and iteration % beta_interval == 0:
            model.para.beta = float(min(model.para.beta * beta_multiplier, beta_max))

        do_fluence_update = (not lock_selection_fluence) and (iteration >= fluence_update_after)
        env.para.update_res = False
        ne.gen_lpd(models, iteration, env)

        dist0 = env.lpd[0]
        sum_prob = np.asarray(dist0.sum_prob[0], dtype=np.float64)
        mean_sum_prob = float(np.mean(sum_prob[np.isfinite(sum_prob)]))
        nnz_total = sum(sum(len(row) for row in mat.data) for mat in dist0.data_)
        mean_active_quats = float(nnz_total) / float(frames.height)

        res_updater = nm.UpdateRescalingFactor(env.photon_counts) if do_fluence_update else None
        comp = nm.compressor(model.inten_.shape, res_updater=res_updater)
        comp.compress_slices(dist0, env.data, env.res_stg, quats, tomo_total=env.tomo_total[0])
        new_inten, new_weight = _gpu_symmetrize_and_divide(
            comp.intensity_, comp.weight_, active_sym, rot_mats_cp, offsets_cp
        )

        if not np.isfinite(new_inten).all():
            print(f"WARNING: non-finite intensity at iter {iteration + 1}; retaining previous valid model", flush=True)
            break

        if res_updater is not None:
            denom = cp.asnumpy(res_updater.demoninator_[0]).astype(np.float64)
            valid_d = np.isfinite(denom) & (denom > 1e-12)
            cur_fl = np.concatenate(list(env.res_stg)).astype(np.float64)
            updated_fl = np.where(valid_d, np.maximum(photon_counts_np, 1.0) / np.maximum(denom, 1e-12), cur_fl)
            updated_fl = np.clip(updated_fl, 1e-3 * np.median(updated_fl), 200.0 * np.median(updated_fl))
            updated_fl /= updated_fl.mean()
            env.res_stg.update([updated_fl])

        # Release NeoEMC E/M-step GPU buffers before PR-Assist so 16 GB P100 GPUs have >12 GB free VRAM
        del comp, dist0, res_updater
        env.lpd = None
        env.tomo_total = None
        cp.get_default_memory_pool().free_all_blocks()

        pr_applied = 0
        pr_eff_alpha = 0.0
        do_pr_now = pr_assist and (iteration + 1 >= pr_start_iter) and (
            ((iteration + 1 - pr_start_iter) % pr_interval == 0) or (iteration + 1 == iterations)
        )
        if do_pr_now:
            t_pr = time.monotonic()
            coh_emc, gas_3d, w_conf = separate_coherent_and_gas_np(new_inten, new_weight, r_min_vox, r_max_vox)
            dm_n = int(pr_dm_steps * 1.25) if (iteration + 1 == iterations) else pr_dm_steps
            er_n = int(pr_er_steps * 1.25) if (iteration + 1 == iterations) else pr_er_steps
            dq_nm_inv = 1.0 / (coordinate_scale * 8500.0 * 0.20664032)
            dx_nm = 1.0 / (den_size * dq_nm_inv)
            pr_raw, rho_state_out = run_gpu_mode_phaser(
                coh_emc,
                w_conf,
                r_min_vox=r_min_vox,
                r_max_vox=r_max_vox,
                num_support=pr_num_support,
                dm_steps=dm_n,
                er_steps=er_n,
                shrinkwrap_sigma=pr_shrinkwrap_sigma,
                rot_mats_cp=rot_mats_cp,
                offsets_cp=offsets_cp,
                starting_rho_cp=rho_state_cp,
                seed=seed + iteration,
                dx_nm=dx_nm,
                uniform_density=pr_uniform_density,
                uniform_band=pr_uniform_band,
                uniform_pull=pr_uniform_pull,
                d5h_z_mirror=(active_sym != "IA"),
                env_r_vox=pr_env_r_vox,
                env_z_vox=pr_env_z_vox,
            )
            rho_state_cp = rho_state_out.get() if hasattr(rho_state_out, "get") else np.asarray(rho_state_out, dtype=np.float32)
            pr_matched = match_radial_power_measured(coh_emc, pr_raw, r_min_vox, r_max_vox)
            blended_coh, pr_eff_alpha = proximal_pr_blend(
                coh_emc,
                pr_matched,
                w_conf,
                r_min_vox=r_min_vox,
                r_max_vox=r_max_vox,
                base_strength=pr_strength,
                low_weight_strength=0.60,
                trust_target=0.045,
                outer_strength_boost=pr_outer_boost,
            )
            pr_clean = patterson_support_filter_gpu(
                blended_coh,
                max_chord_perp_vox=pr_chord_perp_vox,
                max_chord_z_vox=pr_chord_z_vox,
                dx_nm=dx_nm,
            )
            cp.fft.config.get_plan_cache().clear()
            cp.get_default_memory_pool().free_all_blocks()
            # Re-symmetrize on GPU so exact point-group symmetry holds after FFT/Patterson projection
            pr_clean_sym, _ = _gpu_symmetrize_and_divide(
                cp.asarray(pr_clean, dtype=cp.float32),
                cp.ones((den_size, den_size, den_size), dtype=cp.float32),
                active_sym,
                rot_mats_cp,
                offsets_cp,
            )
            cp.get_default_memory_pool().free_all_blocks()
            last_pr_clean = pr_clean_sym
            last_emc_coherent = coh_emc
            last_rho_np = rho_state_cp.astype(np.float32)
            # Keep smooth Poisson gas rate in measured annulus for E-step log-likelihood; use inpainted core inside hole
            new_inten = np.where(rr_vox < r_min_vox, pr_clean_sym, pr_clean_sym + gas_3d).astype(np.float32)
            pr_applied = 1
            print(
                f"  [PR-Assist iter {iteration + 1}] ModePhaser({dm_n}DM+{er_n}ER, supp={pr_num_support}) + Patterson "
                f"eff_alpha={pr_eff_alpha:.3f} I_core(0)={float(pr_clean_sym[den_size//2, den_size//2, den_size//2]):.1f} "
                f"({time.monotonic() - t_pr:.2f}s)",
                flush=True,
            )

        model.inten_ = new_inten
        model.weight_ = new_weight
        cur_fl_all = np.concatenate(list(env.res_stg)).astype(np.float64)

        covered = new_weight > 0
        if prev_inten is not None and np.any(covered):
            rel_rms = float(
                np.linalg.norm(new_inten[covered] - prev_inten[covered])
                / (np.linalg.norm(prev_inten[covered]) + 1e-12)
            )
        else:
            rel_rms = float("nan")
        prev_inten = new_inten.copy()

        shell_vals = new_inten[mid_shell & covered]
        aniso_cv = float(np.std(shell_vals) / (np.mean(shell_vals) + 1e-12)) if len(shell_vals) else float("nan")
        dt = time.monotonic() - t_iter

        row = {
            "iteration": iteration + 1,
            "sym_active": active_sym,
            "beta": round(float(model.para.beta), 7),
            "qdiv": int(qdiv),
            "num_quats": int(len(quats)),
            "mean_sum_prob": round(mean_sum_prob, 4),
            "mean_untempered_ll_proxy": round(mean_sum_prob / float(model.para.beta), 3),
            "mean_active_quats": round(mean_active_quats, 2),
            "rel_rms_change": round(rel_rms, 6) if np.isfinite(rel_rms) else "",
            "shell_aniso_cv": round(aniso_cv, 5),
            "fluence_p05": round(float(np.quantile(cur_fl_all, 0.05)), 4),
            "fluence_median": round(float(np.median(cur_fl_all)), 4),
            "fluence_p95": round(float(np.quantile(cur_fl_all, 0.95)), 4),
            "pr_applied": int(pr_applied),
            "pr_eff_alpha": round(float(pr_eff_alpha), 5),
            "elapsed_s": round(dt, 2),
        }
        history_rows.append(row)

        last_good_inten = new_inten.copy()
        last_good_weight = new_weight.copy()
        last_good_fluence = cur_fl_all.copy()

        if comm.rank == 0:
            print(
                f"Iter {iteration + 1:02d}/{iterations} [{active_sym}]: beta={model.para.beta:.5g} qdiv={qdiv} "
                f"({len(quats)} rots) active={mean_active_quats:.1f} rms_chg={rel_rms:.4f} "
                f"anisoCV={aniso_cv:.3f} ({dt:.2f}s)",
                flush=True,
            )
            if (iteration + 1) % 10 == 0 or (iteration + 1) == iterations:
                extra_ds = {}
                if last_pr_clean is not None:
                    extra_ds["intensity_pr_clean"] = last_pr_clean
                if last_emc_coherent is not None:
                    extra_ds["intensity_emc_coherent"] = last_emc_coherent
                if last_rho_np is not None:
                    extra_ds["real_space_density"] = last_rho_np
                _atomic_write_h5(
                    output,
                    intensity=last_good_inten,
                    weight=last_good_weight,
                    frame_ids=frame_ids,
                    initial_fluence=initial_fluence,
                    final_fluence=last_good_fluence,
                    extra_datasets=extra_ds if extra_ds else None,
                    attrs={
                        "iteration": iteration + 1,
                        "beta": float(model.para.beta),
                        "beta_start": float(beta_start),
                        "beta_max": float(beta_max),
                        "qdiv_final": int(qdiv),
                        "sym_type": sym_type,
                        "sym_burnin_iters": int(sym_burnin_iters),
                        "seed": int(seed),
                        "detector_file": str(detector_path),
                        "selection_file": str(selection_path),
                        "coordinate_scale": float(coordinate_scale),
                        "minimum_detector_radius": float(minimum_detector_radius),
                        "maximum_detector_radius": float(maximum_detector_radius),
                        "grid_extent": int(grid_extent),
                        "lock_selection_fluence": bool(lock_selection_fluence),
                        "pr_assist": bool(pr_assist),
                        "pr_num_support": int(pr_num_support) if pr_assist else 0,
                        "pr_uniform_density": bool(pr_uniform_density) if pr_assist else False,
                        "pr_uniform_band": float(pr_uniform_band) if pr_assist else 0.0,
                        "pr_uniform_pull": float(pr_uniform_pull) if pr_assist else 0.0,
                        "pr_shrinkwrap_sigma": float(pr_shrinkwrap_sigma) if pr_assist else 0.0,
                        "pr_outer_boost": float(pr_outer_boost) if pr_assist else 0.0,
                    },
                )
                with history_csv.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(history_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(history_rows)

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--label", required=True)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--beta-start", type=float, default=0.0005)
    parser.add_argument("--beta-multiplier", type=float, default=1.30)
    parser.add_argument("--beta-interval", type=int, default=3)
    parser.add_argument("--beta-max", type=float, default=0.08)
    parser.add_argument("--quaternion-division", type=int, default=6)
    parser.add_argument("--quaternion-division-improve-interval", type=int, default=9)
    parser.add_argument("--quaternion-division-max", type=int, default=12)
    parser.add_argument("--fluence-update-after", type=int, default=5)
    parser.add_argument("--minimum-detector-radius", type=float, default=31.0)
    parser.add_argument("--maximum-detector-radius", type=float, default=250.0)
    parser.add_argument("--grid-extent", type=int, default=257)
    parser.add_argument(
        "--sym-type",
        type=str,
        default="IA",
        choices=["IA", "IC4", "ID4", "ID4H", "IC5", "ID5", "ID5H"],
    )
    parser.add_argument("--sym-burnin-iters", type=int, default=0)
    parser.add_argument("--lock-selection-fluence", action="store_true")
    parser.add_argument("--pr-assist", action="store_true")
    parser.add_argument("--pr-start-iter", type=int, default=25)
    parser.add_argument("--pr-interval", type=int, default=5)
    parser.add_argument("--pr-num-support", type=int, default=1500)
    parser.add_argument("--pr-dm-steps", type=int, default=60)
    parser.add_argument("--pr-er-steps", type=int, default=40)
    parser.add_argument("--pr-strength", type=float, default=0.22)
    parser.add_argument("--pr-shrinkwrap-sigma", type=float, default=1.1)
    parser.add_argument("--pr-uniform-density", action="store_true")
    parser.add_argument("--pr-uniform-band", type=float, default=0.10)
    parser.add_argument("--pr-uniform-pull", type=float, default=0.75)
    parser.add_argument("--pr-outer-boost", type=float, default=0.0)
    parser.add_argument("--pr-env-r-vox", type=float, default=10.2)
    parser.add_argument("--pr-env-z-vox", type=float, default=24.0)
    parser.add_argument("--pr-chord-perp-vox", type=float, default=29.0)
    parser.add_argument("--pr-chord-z-vox", type=float, default=74.0)
    parser.add_argument("--seed", type=int, default=333)
    args = parser.parse_args()

    out = reconstruct_3d(
        load_config(args.config),
        args.selection,
        result_label=args.label,
        iterations=args.iterations,
        beta_start=args.beta_start,
        beta_multiplier=args.beta_multiplier,
        beta_interval=args.beta_interval,
        beta_max=args.beta_max,
        quaternion_division=args.quaternion_division,
        quaternion_division_improve_interval=args.quaternion_division_improve_interval,
        quaternion_division_max=args.quaternion_division_max,
        fluence_update_after=args.fluence_update_after,
        minimum_detector_radius=args.minimum_detector_radius,
        maximum_detector_radius=args.maximum_detector_radius,
        grid_extent=args.grid_extent,
        sym_type=args.sym_type,
        sym_burnin_iters=args.sym_burnin_iters,
        lock_selection_fluence=args.lock_selection_fluence,
        pr_assist=args.pr_assist,
        pr_start_iter=args.pr_start_iter,
        pr_interval=args.pr_interval,
        pr_num_support=args.pr_num_support,
        pr_dm_steps=args.pr_dm_steps,
        pr_er_steps=args.pr_er_steps,
        pr_strength=args.pr_strength,
        pr_shrinkwrap_sigma=args.pr_shrinkwrap_sigma,
        pr_uniform_density=args.pr_uniform_density,
        pr_uniform_band=args.pr_uniform_band,
        pr_uniform_pull=args.pr_uniform_pull,
        pr_outer_boost=args.pr_outer_boost,
        pr_env_r_vox=args.pr_env_r_vox,
        pr_env_z_vox=args.pr_env_z_vox,
        pr_chord_perp_vox=args.pr_chord_perp_vox,
        pr_chord_z_vox=args.pr_chord_z_vox,
        seed=args.seed,
    )
    print(f"Saved 3D reconstruction: {out}")


if __name__ == "__main__":
    main()
