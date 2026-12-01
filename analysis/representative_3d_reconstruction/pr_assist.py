"""GPU Phase-Retrieval-Assist (PR-EMC) regularizer adapted from Phaser/ModePhaser + adaptive_regularization_study.

Combines:
1. Per-ring OLS separation of stationary XFEL carrier-gas background from coherent nanoparticle scattering,
   marking unmeasured central beamstop voxels (r < r_min_vox) and low-weight missing-wedge spokes as free.
2. CuPy GPU ModePhaser (Difference Map + Error Reduction + Shrinkwrap + D5 real-space symmetry), warm-started
   across EMC iterations to reconstruct both a compact, non-negative 3D real-space particle density rho(r) and
   a speckle-bandlimited 3D Fourier intensity |F(rho)|^2 (including central beamstop inpainting).
3. Shell-power-preserving, coverage-confidence + discrepancy-controlled proximal blending (following the best
   regulators identified in Phaser/runtime/adaptive_regularization_study) so outer-shell voxel shot noise and
   detector-gap spokes are suppressed without biasing the ensemble's radial polydisperse power spectrum.
"""

from __future__ import annotations

import numpy as np


def separate_coherent_and_gas_np(
    inten_np: np.ndarray,
    weight_np: np.ndarray,
    r_min_vox: float,
    r_max_vox: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separate coherent intensity from stationary carrier-gas background numerator on cylindrical (r_perp, z) rings.

    Returns
    -------
    coherent_inten : float32 (N, N, N)
        Gas-halo-subtracted and gap-spoke-regularized coherent 3D intensity.
    gas_expected_inten : float32 (N, N, N)
        Smooth radial isotropic gas-background floor in EMC intensity units (for Poisson E-step consistency).
    w_confidence : float32 (N, N, N)
        Per-voxel coverage confidence in [0, 1] relative to the 80th-percentile weight on each (r_perp, z) ring.
    """
    from scipy.ndimage import gaussian_filter

    n = inten_np.shape[0]
    c = np.float32(0.5 * (n - 1.0))
    ax = np.arange(n, dtype=np.float32) - c
    rp_2d = np.hypot(ax[:, None], ax[None, :])
    rp_int = np.rint(rp_2d).astype(np.int32)
    max_r = int(min(n // 2, np.ceil(r_max_vox)))

    b_gas_rz = np.zeros((max_r + 1, n), dtype=np.float32)
    i_ring_rz = np.zeros((max_r + 1, n), dtype=np.float32)
    w_p80_rz = np.ones((max_r + 1, n), dtype=np.float32)
    w_mean_rz = np.ones((max_r + 1, n), dtype=np.float32)

    for r0 in range(2, max_r + 1):
        m_ring = rp_int == r0
        if m_ring.sum() < 12:
            continue
        w_sl = weight_np[m_ring, :].astype(np.float64)
        num_sl = inten_np[m_ring, :].astype(np.float64) * w_sl
        w_mean = w_sl.mean(axis=0)
        n_mean = num_sl.mean(axis=0)
        dw = w_sl - w_mean[None, :]
        dn = num_sl - n_mean[None, :]
        var_w = (dw * dw).mean(axis=0)
        cov_wn = (dw * dn).mean(axis=0)
        w_avg_I = n_mean / np.maximum(w_mean, 1e-12)
        slope = np.where(
            var_w > 1e-4 * (w_mean ** 2 + 1e-12),
            np.clip(cov_wn / np.maximum(var_w, 1e-18), 0.0, w_avg_I),
            w_avg_I,
        )
        intercept = np.maximum(n_mean - slope * w_mean, 0.0)
        b_gas_rz[r0, :] = intercept.astype(np.float32)
        i_ring_rz[r0, :] = slope.astype(np.float32)
        w_p80_rz[r0, :] = np.maximum(np.percentile(w_sl, 80.0, axis=0), 1e-6).astype(np.float32)
        w_mean_rz[r0, :] = np.maximum(w_mean, 1e-6).astype(np.float32)

    b_gas_smooth = gaussian_filter(b_gas_rz, sigma=(2.5, 2.5))
    rr_rz = np.hypot(np.arange(max_r + 1, dtype=np.float32)[:, None], ax[None, :])
    taper_rz = np.clip((rr_rz - 42.0) / 18.0, 0.0, 1.0)
    b_gas_smooth *= taper_rz

    # Smooth isotropic gas floor in intensity units (estimated from rp >= 10 where missing-wedge W contrast is strong)
    gas_i_rz = b_gas_smooth / np.maximum(w_p80_rz, 1e-4)
    r_rz_int = np.clip(np.rint(rr_rz).astype(np.int32), 0, max_r)
    rp_grid = np.arange(max_r + 1, dtype=np.float32)[:, None]
    gas_shell_1d = np.zeros(max_r + 1, dtype=np.float64)
    for rb in range(int(r_min_vox), max_r + 1):
        mr = (r_rz_int == rb) & (rp_grid >= 10.0)
        if not np.any(mr):
            mr = r_rz_int == rb
        if np.any(mr):
            gas_shell_1d[rb] = float(np.median(gas_i_rz[mr]))

    rp_clipped = np.clip(rp_int, 0, max_r)
    coherent = np.zeros_like(inten_np, dtype=np.float32)
    gas_3d = np.zeros_like(inten_np, dtype=np.float32)
    w_conf = np.zeros_like(inten_np, dtype=np.float32)

    for iz in range(n):
        w2 = weight_np[:, :, iz]
        v2 = inten_np[:, :, iz]
        r2_tot = np.hypot(rp_2d, abs(float(ax[iz])))
        r2_idx = np.clip(np.rint(r2_tot).astype(np.int32), 0, max_r)
        iso_gas_i = gas_shell_1d[r2_idx].astype(np.float32)

        # Near the 5-fold polar axis (rp < 10), azimuthal W variation vanishes so OLS intercept underestimates gas;
        # blend smoothly to the spherical-shell isotropic gas rate iso_gas_i * w2 so polar high-q_|| is cleanly de-floored.
        polar_w = np.clip((rp_2d - 5.0) / 7.0, 0.0, 1.0)
        bg2_ols = b_gas_smooth[rp_clipped, iz]
        bg2 = polar_w * np.maximum(bg2_ols, 0.85 * iso_gas_i * w2) + (1.0 - polar_w) * (iso_gas_i * w2)
        iring2 = np.maximum(i_ring_rz[rp_clipped, iz] - (1.0 - polar_w) * iso_gas_i, 0.0)
        wp80 = w_p80_rz[rp_clipped, iz]

        num_sub = np.maximum(v2 * w2 - bg2, 0.0)
        v_sub = np.zeros_like(v2)
        np.divide(num_sub, w2, out=v_sub, where=w2 > 1e-8)

        conf2 = np.clip(w2 / (wp80 + 1e-8), 0.0, 1.0)
        spoke_alpha = np.clip(w2 / (0.45 * wp80 + 1e-8), 0.0, 1.0)
        outer_blend = np.clip((r2_tot - 55.0) / 20.0, 0.0, 1.0)
        eff_alpha = 1.0 - outer_blend * (1.0 - spoke_alpha)

        in_annulus = (r2_tot >= r_min_vox) & (r2_tot <= r_max_vox) & (w2 > 0)
        coherent[:, :, iz] = np.where(in_annulus, eff_alpha * v_sub + (1.0 - eff_alpha) * iring2, 0.0)
        gas_3d[:, :, iz] = np.where(in_annulus, iso_gas_i, 0.0)
        w_conf[:, :, iz] = np.where(in_annulus, conf2, 0.0)

    return coherent, gas_3d, w_conf


def estimate_equatorial_guinier_i0(coherent_np: np.ndarray, r_min_vox: float) -> float:
    """Estimate physical single-particle I(q=0) from inner equatorial boundary using exact Bessel/Guinier bounds.

    For a D ~ 28-33 nm bipyramid/cylinder, [2*J1(2*pi*q_perp*R)/(2*pi*q_perp*R)]^2 at r_min_vox ~ 16 (q ~ 0.018 nm^-1)
    has I(0) / I_eq(r_min) in [1.38, 1.85]. Fitting a naive log-linear line out to r=30 near the first Bessel zero
    overestimates the slope by ~3x (forcing split-dimer ghosts); guarding [1.35, 1.95] * edge_med prevents dimer splitting.
    """
    n = coherent_np.shape[0]
    c = n // 2
    ax = np.arange(n, dtype=np.float32) - np.float32(0.5 * (n - 1.0))
    rp2 = np.hypot(ax[:, None], ax[None, :])
    slab = coherent_np[:, :, c - 1 : c + 2].mean(axis=2)
    edge_ring = (rp2 >= r_min_vox + 0.5) & (rp2 <= r_min_vox + 3.0) & (slab > 1e-3)
    if edge_ring.sum() < 10:
        return float(coherent_np.max())
    edge_med = float(np.median(slab[edge_ring]))

    r_lo = max(r_min_vox + 0.8, 16.6)
    r_hi = min(r_lo + 5.5, 22.5)
    m = (rp2 >= r_lo) & (rp2 <= r_hi) & (slab > 1e-2)
    if m.sum() >= 20:
        slope, log_i0 = np.polyfit((rp2[m] ** 2).astype(np.float64), np.log(slab[m].astype(np.float64)), 1)
        # Correct Bessel secant curvature on x in [1.65, 2.25] (~1.28x steeper than x->0 Guinier slope)
        r0_sq = float(np.mean(rp2[edge_ring] ** 2))
        guinier_slope = min(float(slope) / 1.28, -1e-4)
        i0_est = float(edge_med * np.exp(-guinier_slope * r0_sq))
    else:
        i0_est = 1.60 * edge_med
    return float(np.clip(i0_est, 1.35 * edge_med, 1.95 * edge_med))


def run_gpu_mode_phaser(
    coherent_np: np.ndarray,
    w_conf_np: np.ndarray,
    *,
    r_min_vox: float,
    r_max_vox: float,
    num_support: int,
    dm_steps: int,
    er_steps: int,
    shrinkwrap_sigma: float,
    rot_mats_cp: list,
    offsets_cp: list,
    starting_rho_cp=None,
    seed: int = 333,
    dx_nm: float = 2.3308,
    uniform_density: bool = False,
    uniform_band: float = 0.10,
    uniform_pull: float = 0.75,
    d5h_z_mirror: bool = True,
    env_r_vox: float = 10.2,
    env_z_vox: float = 24.0,
):
    """Run CuPy GPU ModePhaser (DM/RAAR + ER + Shrinkwrap + recentering + D5/D5h/D4h real-space symmetry).

    When ``uniform_density=True``, enforces a quasi-uniform (flat-top) bulk interior electron density
    ``rho(r) ~ rho_0`` on the eroded interior core ``S_core`` of the nanoparticle support while allowing
    smooth sub-voxel partial-volume occupancy ``[0, (1 + uniform_band)*rho_0]`` on the 1-voxel faceted
    surface skin ``S \\ S_core``. This eliminates low-q beamstop loose modes (central spikes and mid-body
    hollowing) and locks the inpainted central peak self-consistently from measured shells.
    """
    import cupy as cp
    from cupyx.scipy import ndimage as cu_ndimage

    cp.get_default_memory_pool().free_all_blocks()
    n = coherent_np.shape[0]
    c = 0.5 * (n - 1.0)
    # Scale real-space voxel parameters continuously from 385^3 calibration (dx_ref = 2.3308 nm/vox)
    vox_scale = float(2.3308 / max(dx_nm, 0.2))
    eff_num_support = max(int(round(num_support * (vox_scale ** 3))), 200)
    eff_sigma = float(shrinkwrap_sigma * vox_scale)

    ax_cp = cp.arange(n, dtype=cp.float32) - np.float32(c)
    rp2_cp = cp.hypot(ax_cp[:, None], ax_cp[None, :])
    uz_cp = cp.abs(ax_cp)[None, None, :]
    rr_cp = cp.sqrt(rp2_cp[:, :, None] ** 2 + uz_cp ** 2)

    fobs_cp = cp.sqrt(cp.maximum(cp.asarray(coherent_np, dtype=cp.float32), 0.0))
    conf_cp = cp.asarray(w_conf_np, dtype=cp.float32)
    obs_mask = (rr_cp >= float(r_min_vox + 0.5)) & (rr_cp <= float(r_max_vox - 0.5)) & (conf_cp >= 0.15)
    del rr_cp, conf_cp

    if uniform_density:
        # Generous physical single-particle envelope (default D <= 47 nm, L <= 112 nm; configurable for larger rods)
        loose_env = (
            (rp2_cp[:, :, None] / np.float32(env_r_vox * vox_scale)) ** 2
            + (uz_cp / np.float32(env_z_vox * vox_scale)) ** 2
        ) <= np.float32(1.0)
        bipy_level = np.float32(1.0) - (
            rp2_cp[:, :, None] / np.float32(0.69 * env_r_vox * vox_scale)
            + uz_cp / np.float32(0.75 * env_z_vox * vox_scale)
        )
        seed_supp = (bipy_level > 0.0) & loose_env
        del bipy_level

        st_grid = np.indices((3, 3, 3)) - 1
        struct_18 = cp.asarray((st_grid[0] ** 2 + st_grid[1] ** 2 + st_grid[2] ** 2) <= 2)

        def _recenter_com_cp(arr_cp):
            pos = cp.maximum(arr_cp, 0.0) * loose_env
            tot = float(pos.sum())
            if tot <= 1e-12:
                return arr_cp
            sx = int(round(float(cp.sum(pos * ax_cp[:, None, None])) / tot))
            sy = int(round(float(cp.sum(pos * ax_cp[None, :, None])) / tot))
            sz = int(round(float(cp.sum(pos * ax_cp[None, None, :])) / tot))
            if sx == 0 and sy == 0 and sz == 0:
                return arr_cp
            return cp.roll(arr_cp, shift=(-sx, -sy, -sz), axis=(0, 1, 2))

        def _symmetrize_ud_d5(arr_cp):
            arr_c = _recenter_com_cp(arr_cp)
            if rot_mats_cp:
                acc = cp.zeros_like(arr_c)
                for rm, off in zip(rot_mats_cp, offsets_cp):
                    acc += cu_ndimage.affine_transform(arr_c, rm, offset=off, order=1, mode="constant", cval=0.0)
                acc *= np.float32(1.0 / len(rot_mats_cp))
            else:
                acc = arr_c
            # Real-space pentagonal bipyramid has point group D5h (D5 + z->-z mirror), NOT 3D inversion r->-r
            if d5h_z_mirror:
                acc = np.float32(0.5) * (acc + acc[:, :, ::-1])
            return acc

        def _proj_fourier_ud(x_cp):
            F = cp.fft.fftshift(cp.fft.fftn(cp.fft.ifftshift(x_cp).astype(cp.complex64)))
            mag = cp.abs(F)
            sel = obs_mask & (mag > 1e-12)
            F = cp.where(sel, F * (fobs_cp / cp.maximum(mag, 1e-12)), F)
            return cp.real(cp.fft.fftshift(cp.fft.ifftn(cp.fft.ifftshift(F)))).astype(cp.float32)

        if starting_rho_cp is None:
            rng = np.random.default_rng(seed)
            noise_cp = cp.asarray(rng.random((n, n, n), dtype=np.float32) * 0.30 + 0.85, dtype=cp.float32)
            cur = cu_ndimage.gaussian_filter(seed_supp.astype(cp.float32), sigma=0.65 * vox_scale) * noise_cp
            del noise_cp
            F0 = cp.fft.fftshift(cp.fft.fftn(cp.fft.ifftshift(cur).astype(cp.complex64)))
            mag0 = cp.abs(F0)
            del F0
            scale0 = float(cp.sum(fobs_cp[obs_mask] * mag0[obs_mask]) / cp.maximum(cp.sum(mag0[obs_mask] ** 2), 1e-12))
            del mag0
            cur *= np.float32(max(scale0, 1e-5))
            support = seed_supp.copy()
            del seed_supp
            schedule = (
                [("RAAR", eff_sigma * 1.25, uniform_pull * 0.72)] * 60
                + [("RAAR", eff_sigma * 1.05, uniform_pull)] * dm_steps
                + [("ER", eff_sigma, uniform_pull)] * er_steps
            )
        else:
            del seed_supp
            start_gpu = cp.asarray(starting_rho_cp, dtype=cp.float32)
            cur = _recenter_com_cp(start_gpu) * loose_env
            del start_gpu
            F0 = cp.fft.fftshift(cp.fft.fftn(cp.fft.ifftshift(cur).astype(cp.complex64)))
            mag0 = cp.abs(F0)
            del F0
            scale0 = float(cp.sum(fobs_cp[obs_mask] * mag0[obs_mask]) / cp.maximum(cp.sum(mag0[obs_mask] ** 2), 1e-12))
            del mag0
            if np.isfinite(scale0) and scale0 > 1e-5:
                cur *= np.float32(scale0)
            p1_init = _proj_fourier_ud(cur)
            probe0 = _symmetrize_ud_d5(cp.maximum(np.float32(0.70) * p1_init + np.float32(0.30) * cur, 0.0)) * loose_env
            del p1_init
            sm0 = cu_ndimage.gaussian_filter(probe0, sigma=eff_sigma * 1.05) * loose_env
            del probe0
            thr0 = cp.partition(sm0.ravel(), -eff_num_support)[-eff_num_support]
            support = (sm0 >= thr0) & loose_env
            del sm0
            schedule = (
                [("RAAR", eff_sigma * 1.05, uniform_pull)] * dm_steps
                + [("ER", eff_sigma, uniform_pull)] * er_steps
            )

        del rp2_cp, uz_cp
        core_mask = cu_ndimage.binary_erosion(support, structure=struct_18, iterations=1)
        raar_beta = np.float32(0.87)

        def _proj_uniform_direct(x_cp, pull_strength: float):
            core_vals = x_cp[core_mask]
            if core_vals.size >= 30:
                pos_core = core_vals[core_vals > 0.0]
                if pos_core.size >= 20:
                    rho0 = float(cp.percentile(pos_core, 80.0)) if uniform_band >= 0.20 else float(cp.median(pos_core))
                else:
                    rho0 = max(float(cp.mean(core_vals)), 1e-6)
                del pos_core
            else:
                supp_vals = x_cp[support & (x_cp > 0.0)]
                rho0 = float(cp.median(supp_vals)) if supp_vals.size >= 10 else 1e-4
                del supp_vals
            del core_vals

            up_band = min(uniform_band, 0.08) if uniform_band >= 0.20 else uniform_band
            hi_cap = np.float32(rho0 * (1.0 + up_band))
            lo_core = np.float32(rho0 * max(1.0 - uniform_band, 0.0))
            rho0_f = np.float32(rho0)

            out = cp.where(support, cp.clip(x_cp, np.float32(0.0), hi_cap), np.float32(0.0))
            c_vals = cp.clip(x_cp[core_mask], lo_core, hi_cap)
            out[core_mask] = np.float32(1.0 - pull_strength) * c_vals + np.float32(pull_strength) * rho0_f
            del c_vals
            return out

        for step, (algo, sig, pull_now) in enumerate(schedule):
            p1 = _proj_fourier_ud(cur)
            if step > 0 and step % 10 == 0:
                probe = _symmetrize_ud_d5(cp.maximum(np.float32(0.70) * p1 + np.float32(0.30) * cur, 0.0)) * loose_env
                sm = cu_ndimage.gaussian_filter(probe, sigma=sig) * loose_env
                del probe
                thr = cp.partition(sm.ravel(), -eff_num_support)[-eff_num_support]
                support = (sm >= thr) & loose_env
                del sm
                core_mask = cu_ndimage.binary_erosion(support, structure=struct_18, iterations=1)
                cur = _symmetrize_ud_d5(cur)
                p1 = _proj_fourier_ud(cur)

            if algo == "ER":
                cur = _proj_uniform_direct(p1, pull_now)
            else:
                p2 = _proj_uniform_direct(np.float32(2.0) * p1 - cur, pull_now)
                cur = raar_beta * cur + raar_beta * p2 + (np.float32(1.0) - np.float32(2.0) * raar_beta) * p1
                del p2
            del p1

        p1_f = _proj_fourier_ud(_symmetrize_ud_d5(cur))
        probe_f = _symmetrize_ud_d5(cp.maximum(np.float32(0.70) * p1_f + np.float32(0.30) * cur, 0.0)) * loose_env
        del cur
        sm_f = cu_ndimage.gaussian_filter(probe_f, sigma=eff_sigma) * loose_env
        del probe_f
        thr_f = cp.partition(sm_f.ravel(), -eff_num_support)[-eff_num_support]
        support = (sm_f >= thr_f) & loose_env
        del sm_f, fobs_cp, obs_mask
        core_mask = cu_ndimage.binary_erosion(support, structure=struct_18, iterations=1)
        rho_tmp = _symmetrize_ud_d5(_proj_uniform_direct(p1_f, uniform_pull)) * loose_env
        del p1_f, loose_env
        rho_final = _proj_uniform_direct(rho_tmp, uniform_pull)
        del rho_tmp, support, core_mask
        rho_final_np = rho_final.astype(cp.float32).get()

        F_final = cp.fft.fftshift(cp.fft.fftn(cp.fft.ifftshift(rho_final).astype(cp.complex64)))
        del rho_final
        pr_inten_np = (cp.abs(F_final) ** 2).astype(cp.float32).get()
        del F_final
        cp.fft.config.get_plan_cache().clear()
        cp.get_default_memory_pool().free_all_blocks()
        return pr_inten_np, rho_final_np

    i0_est = estimate_equatorial_guinier_i0(coherent_np, r_min_vox)
    f0_target = np.float32(np.sqrt(max(i0_est, 1.0)))
    dc_mask = (rp2_cp[:, :, None] ** 2 + uz_cp ** 2) <= 2.25

    # Connected single-particle bounding domain prevents split-dimer ghosts
    loose_env = (
        (rp2_cp[:, :, None] / np.float32(env_r_vox * vox_scale)) ** 2
        + (uz_cp / np.float32(env_z_vox * vox_scale)) ** 2
    ) <= np.float32(1.0)
    seed_bipy = cp.maximum(
        np.float32(1.0) - (rp2_cp[:, :, None] / np.float32(7.2 * vox_scale) + uz_cp / np.float32(18.0 * vox_scale)),
        np.float32(0.0),
    )

    def _recenter_rho_cp(arr_cp):
        """Shift dominant smoothed density maximum onto (c, c, c) to break symmetric dimer saddle points."""
        sm_c = cu_ndimage.gaussian_filter(cp.maximum(arr_cp, 0.0), sigma=2.8 * vox_scale)
        if float(sm_c.max()) <= 1e-12:
            return arr_cp
        ix, iy, iz = [int(v) for v in np.unravel_index(int(cp.argmax(sm_c)), sm_c.shape)]
        ic = int(round(c))
        sx, sy, sz = ix - ic, iy - ic, iz - ic
        if sx == 0 and sy == 0 and sz == 0:
            return arr_cp
        return cp.roll(arr_cp, shift=(-sx, -sy, -sz), axis=(0, 1, 2))

    if starting_rho_cp is None:
        rng = np.random.default_rng(seed)
        noise_cp = cp.asarray(rng.random((n, n, n), dtype=np.float32) * 0.5 + 0.75, dtype=cp.float32)
        cur = seed_bipy * noise_cp
        cur *= f0_target / cp.maximum(cur.sum(), 1e-6)
        support = (seed_bipy > 0.02) & loose_env
        schedule = [("DM", eff_sigma * 1.2)] * 45 + [("ER", eff_sigma * 1.05)] * 25
        schedule += [("DM", eff_sigma)] * dm_steps + [("ER", eff_sigma)] * er_steps
    else:
        cur = _recenter_rho_cp(starting_rho_cp.copy()) * loose_env
        if float(cur[int(c), int(c), int(c)]) <= 1e-7:
            cur = np.float32(0.5) * cur + np.float32(0.5) * seed_bipy * (f0_target / cp.maximum(seed_bipy.sum(), 1e-6))
        sm0 = cu_ndimage.gaussian_filter(cp.maximum(cur, 0.0), sigma=eff_sigma) * loose_env
        thr0 = cp.partition(sm0.ravel(), -eff_num_support)[-eff_num_support]
        support = (sm0 >= thr0) & loose_env
        schedule = [("DM", eff_sigma)] * dm_steps + [("ER", eff_sigma)] * er_steps

    def _symmetrize_rho_d5(arr_cp):
        arr_c = _recenter_rho_cp(arr_cp)
        if not rot_mats_cp:
            return arr_c
        acc = cp.zeros_like(arr_c)
        for rm, off in zip(rot_mats_cp, offsets_cp):
            acc += cu_ndimage.affine_transform(arr_c, rm, offset=off, order=1, mode="constant", cval=0.0)
        acc *= np.float32(1.0 / len(rot_mats_cp))
        acc = np.float32(0.5) * (acc + acc[::-1, ::-1, ::-1])
        return acc

    def _proj_fourier(x_cp, anchor_dc: bool):
        F = cp.fft.fftshift(cp.fft.fftn(cp.fft.ifftshift(x_cp).astype(cp.complex64)))
        mag = cp.abs(F)
        sel = obs_mask & (mag > 1e-12)
        F = cp.where(sel, F * (fobs_cp / cp.maximum(mag, 1e-12)), F)
        if anchor_dc:
            F = cp.where(dc_mask & (mag > 1e-12), F * (f0_target / cp.maximum(mag, 1e-12)), F)
        return cp.real(cp.fft.fftshift(cp.fft.ifftn(cp.fft.ifftshift(F)))).astype(cp.float32)

    def _proj_direct(x_cp):
        return cp.where(support & (x_cp > 0.0), x_cp, np.float32(0.0))

    total_steps = len(schedule)
    for step, (algo, sig) in enumerate(schedule):
        if step > 0 and step % 10 == 0:
            pos_cur = _symmetrize_rho_d5(cp.maximum(cur, 0.0)) * loose_env
            cur = cp.where(cur > 0, pos_cur, cur)
            sm = cu_ndimage.gaussian_filter(pos_cur, sigma=sig) * loose_env
            thr = cp.partition(sm.ravel(), -eff_num_support)[-eff_num_support]
            support = (sm >= thr) & loose_env

        anchor_dc = step < int(0.70 * total_steps)
        if algo == "ER":
            cur = _proj_fourier(_proj_direct(cur), anchor_dc)
        else:
            p1 = _proj_fourier(cur, anchor_dc)
            p2 = _proj_direct(np.float32(2.0) * p1 - cur)
            cur = cur + (p2 - p1)

    rho_final = _symmetrize_rho_d5(_proj_direct(cur)) * loose_env
    sm_f = cu_ndimage.gaussian_filter(rho_final, sigma=eff_sigma) * loose_env
    thr_f = cp.partition(sm_f.ravel(), -eff_num_support)[-eff_num_support]
    support = (sm_f >= thr_f) & loose_env
    rho_final = cp.where(support & (rho_final > 0.0), rho_final, np.float32(0.0))

    F_final = cp.fft.fftshift(cp.fft.fftn(cp.fft.ifftshift(rho_final).astype(cp.complex64)))
    pr_inten_np = (cp.abs(F_final) ** 2).astype(cp.float32).get()
    return pr_inten_np, rho_final


def match_radial_power_measured(
    reference_np: np.ndarray,
    projected_np: np.ndarray,
    r_min_vox: float,
    r_max_vox: float,
) -> np.ndarray:
    """Match projected radial shell power to reference on measured shells; match boundary scale inside beamstop."""
    import cupy as cp

    n = reference_np.shape[0]
    c = np.float32(0.5 * (n - 1.0))
    ax_cp = cp.arange(n, dtype=cp.float32) - c
    rr_cp = cp.sqrt(ax_cp[:, None, None] ** 2 + ax_cp[None, :, None] ** 2 + ax_cp[None, None, :] ** 2)
    shell_cp = cp.rint(rr_cp).astype(cp.int32)
    max_s = int(shell_cp.max())

    ref_cp = cp.asarray(reference_np, dtype=cp.float32)
    prj_cp = cp.asarray(projected_np, dtype=cp.float32)
    ref_p = cp.bincount(shell_cp.ravel(), weights=ref_cp.ravel(), minlength=max_s + 1).get().astype(np.float64)
    prj_p = cp.bincount(shell_cp.ravel(), weights=prj_cp.ravel(), minlength=max_s + 1).get().astype(np.float64)

    scale = np.ones(max_s + 1, dtype=np.float64)
    r0_i = int(np.ceil(r_min_vox))
    r1_i = int(np.floor(r_max_vox))
    valid = (np.arange(max_s + 1) >= r0_i) & (np.arange(max_s + 1) <= r1_i) & (prj_p > 1e-20)
    scale[valid] = ref_p[valid] / prj_p[valid]

    # Inside the central beamstop hole (< r0_i), preserve ModePhaser's physical central-peak shape scaled continuously
    # to the inner measured boundary [r0_i + 1, r0_i + 4]
    bnd_s = slice(r0_i + 1, min(r0_i + 5, r1_i))
    bnd_scale = float(np.median(scale[bnd_s])) if np.any(prj_p[bnd_s] > 1e-20) else 1.0
    scale[:r0_i] = bnd_scale
    scale[r1_i + 1 :] = 0.0

    scale_cp = cp.asarray(scale, dtype=cp.float32)
    return (prj_cp * scale_cp[shell_cp]).astype(cp.float32).get()


def patterson_support_filter_gpu(
    inten_with_inpainted_core_np: np.ndarray,
    *,
    max_chord_perp_vox: float = 29.0,
    max_chord_z_vox: float = 74.0,
    rolloff_vox: float = 3.5,
    dx_nm: float = 2.3308,
) -> np.ndarray:
    """Enforce exact physical compact-autocorrelation (Patterson) bandlimit of a bounded nanoparticle ensemble."""
    import cupy as cp

    n = inten_with_inpainted_core_np.shape[0]
    c = 0.5 * (n - 1.0)
    vox_scale = float(2.3308 / max(dx_nm, 0.2))
    ax_cp = cp.arange(n, dtype=cp.float32) - np.float32(c)
    up_cp = cp.hypot(ax_cp[:, None], ax_cp[None, :])
    uz_cp = cp.abs(ax_cp)[None, None, :]

    # Smooth Fermi/cosine-like rolloff envelope around maximum physical bipyramid chord (2*R <= 68 nm, L <= 172 nm lag)
    w_perp = 1.0 / (1.0 + cp.exp((up_cp[:, :, None] - np.float32(max_chord_perp_vox * vox_scale)) / np.float32(rolloff_vox * vox_scale)))
    w_z = 1.0 / (1.0 + cp.exp((uz_cp - np.float32(max_chord_z_vox * vox_scale)) / np.float32(rolloff_vox * vox_scale)))
    win_cp = (w_perp * w_z).astype(cp.float32)
    del w_perp, w_z, up_cp, uz_cp

    I_cp = cp.asarray(inten_with_inpainted_core_np, dtype=cp.float32)
    patt_cp = cp.fft.fftshift(cp.fft.ifftn(cp.fft.ifftshift(I_cp)))
    del I_cp
    patt_cp *= win_cp
    del win_cp
    I_filt = cp.real(cp.fft.fftshift(cp.fft.fftn(cp.fft.ifftshift(patt_cp)))).astype(cp.float32)
    del patt_cp
    out_np = cp.maximum(I_filt, 0.0).get()
    del I_filt
    cp.fft.config.get_plan_cache().clear()
    cp.get_default_memory_pool().free_all_blocks()
    return out_np


def proximal_pr_blend(
    coherent_np: np.ndarray,
    pr_shell_matched_np: np.ndarray,
    w_conf_np: np.ndarray,
    *,
    r_min_vox: float,
    r_max_vox: float,
    base_strength: float = 0.18,
    low_weight_strength: float = 0.55,
    trust_target: float = 0.035,
    outer_strength_boost: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Blend coherent EMC intensity with shell-matched ModePhaser intensity using confidence + trust control."""
    import cupy as cp

    n = coherent_np.shape[0]
    c = np.float32(0.5 * (n - 1.0))
    ax_cp = cp.arange(n, dtype=cp.float32) - c
    rr_cp = cp.sqrt(ax_cp[:, None, None] ** 2 + ax_cp[None, :, None] ** 2 + ax_cp[None, None, :] ** 2)

    coh_cp = cp.asarray(coherent_np, dtype=cp.float32)
    prm_cp = cp.asarray(pr_shell_matched_np, dtype=cp.float32)
    conf_cp = cp.asarray(w_conf_np, dtype=cp.float32)

    # Discrepancy-controlled scale factor on well-covered measured shells (from Phaser reconstruct_regularized.py)
    hi_mask = (rr_cp >= np.float32(r_min_vox + 2.0)) & (rr_cp <= np.float32(r_max_vox - 2.0)) & (conf_cp >= 0.5) & (coh_cp > 1e-3)
    if int(hi_mask.sum()) > 0:
        denom = float(cp.linalg.norm(coh_cp[hi_mask]))
        diff = float(cp.linalg.norm((prm_cp - coh_cp)[hi_mask]))
        eff_base = min(base_strength, trust_target * denom / max(diff, 1e-12)) if denom > 1e-12 else base_strength
    else:
        eff_base = base_strength

    # Optional gentle radial increase in outer shot-noise-limited shells while preserving shell power
    if outer_strength_boost > 0.0:
        r_ramp = cp.clip((rr_cp - np.float32(85.0)) / np.float32(max(r_max_vox - 85.0, 1.0)), 0.0, 1.0)
        eff_base_3d = np.float32(eff_base) + np.float32(outer_strength_boost) * r_ramp
    else:
        eff_base_3d = np.float32(eff_base)

    # Stronger PR support inpainting where weight confidence is weak (detector-gap spokes & outer noisy voxels)
    local_alpha = eff_base_3d + (np.float32(low_weight_strength) - eff_base_3d) * (np.float32(1.0) - cp.clip(conf_cp, 0.0, 1.0))
    blended = (np.float32(1.0) - local_alpha) * coh_cp + local_alpha * prm_cp
    # Inside unmeasured central beamstop hole (rr < r_min_vox), adopt the continuous ModePhaser inpainted core
    blended = cp.where(rr_cp < np.float32(r_min_vox), prm_cp, blended)
    blended = cp.where(rr_cp > np.float32(r_max_vox), np.float32(0.0), cp.maximum(blended, 0.0)).astype(cp.float32)
    return blended.get(), float(eff_base)
