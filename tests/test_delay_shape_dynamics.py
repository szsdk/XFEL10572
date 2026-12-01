"""Unit tests for SZ-21 unclipped bipyramid models and delay-dynamics statistics."""

from __future__ import annotations

import numpy as np
import polars as pl

from analysis.delay_shape_dynamics.analyze_mcmc_dynamics import (
    _quat_to_long_axis_cos_z,
    best_harmonic_fit,
    compute_within_run_effects,
)
from analysis.delay_shape_dynamics.deformable_model import (
    DeformableBipyramid,
    UnclippedFiveFoldBipyramid,
    build_deformable_bipyramid_composer,
    build_unclipped_fivefold_composer,
)
from analysis.delay_shape_dynamics.evaluate_sz16_udpr_delay_series import (
    measure_d5h_udpr_pentagon_and_core,
)
from analysis.delay_shape_dynamics.score_3d_template_worker import (
    parabolic_peak_log_scale,
    scale_anisotropic_3d_volume,
)


def test_unclipped_models_positive_determinants_and_extreme_ratios():
    for tip_ratio in (0.02, 0.45, 0.94):
        m = UnclippedFiveFoldBipyramid(length=0.04, diameter=0.018, tip_ratio=tip_ratio)
        ft = m.fourier_transform()
        assert ft.shape == (30,)
        dets = np.linalg.det(ft["transform"])
        assert np.all(dets > 0.0)

    for end_ratio, pp, bf in [(0.02, 0.85, 0.0), (0.50, 1.4, 0.65), (0.94, 2.25, -0.80)]:
        d = DeformableBipyramid(
            length=0.035,
            radius=0.012,
            end_ratio=end_ratio,
            profile_power=pp,
            bend_fraction=bf,
            twist_angle=0.8,
            corner_truncation=0.28,
        )
        ft = d.fourier_transform()
        assert ft.shape == (180,)
        dets = np.linalg.det(ft["transform"])
        assert np.all(dets > 0.0)


def test_composers_and_quaternion_long_axis():
    c1 = build_unclipped_fivefold_composer()
    c2 = build_deformable_bipyramid_composer()
    assert c1.particle.obj.fourier_transform().shape == (30,)
    assert c2.particle.obj.fourier_transform().shape == (180,)

    # Identity quaternion -> local +y stays along lab +y -> uz = 0
    q_id = np.array([[1.0, 0.0, 0.0, 0.0]])
    cz_id, _ = _quat_to_long_axis_cos_z(q_id)
    assert np.isclose(cz_id[0], 0.0)

    # 90 deg rotation around x maps +y -> +z -> |uz| = 1
    s = np.sqrt(0.5)
    q_rot_x = np.array([[s, s, 0.0, 0.0]])
    cz_x, _ = _quat_to_long_axis_cos_z(q_rot_x)
    assert np.isclose(cz_x[0], 1.0)


def test_harmonic_fit_recovers_period():
    delays = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0, 30.0, 50.0] * 2)
    rng = np.random.default_rng(42)
    y = 3.0 * np.cos(2.0 * np.pi * delays / 18.0 + 0.4) + rng.normal(0.0, 0.3, len(delays))
    res = best_harmonic_fit(delays, y, max_delay=50.0)
    assert abs(res["T_ps"] - 18.0) <= 1.5
    assert res["p_osc"] < 1e-4


def test_within_run_effects_and_mod4_exclusion():
    rows = []
    for run_id, delay in [(50, 5.0), (80, 20.0)]:
        for mod12, pump_on, shift in [(0, True, 2.0), (4, False, -99.0 if run_id == 50 else 0.0), (8, False, 0.0)]:
            for i in range(8):
                rows.append({
                    "sample": "test",
                    "run": run_id,
                    "laser_fluence_mj_cm2": 10.0,
                    "delay_ps": delay,
                    "pump_laser_scheme": "ON/OFF/OFF",
                    "pump_laser_on": pump_on,
                    "mod12": mod12,
                    "L": 50.0 + shift,
                })
    df = pl.DataFrame(rows)
    paired, _ = compute_within_run_effects(df, ["L"], avoid_mod4_runs={50}, min_frames_per_arm=5)
    assert paired.height == 2
    assert np.allclose(paired["d_L_mean"].to_numpy(), [2.0, 2.0])


def test_sz16_anisotropic_3d_scaling_and_parabolic_peak():
    n = 41
    ax = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    qx, qy, qz = np.meshgrid(ax, ax, ax, indexing="ij")
    vol = np.exp(-0.02 * (qx ** 2 + qy ** 2) - 0.05 * (qz ** 2)).astype(np.float32)

    # Real-space waist expansion scale_perp > 1 compresses reciprocal-space (qx, qy) width
    scaled = scale_anisotropic_3d_volume(vol, scale_perp=1.25, scale_z=0.80)
    assert scaled.shape == vol.shape
    assert np.isclose(scaled[20, 20, 20], 1.0, atol=1e-5)
    assert scaled[25, 20, 20] < vol[25, 20, 20]
    assert scaled[20, 20, 25] > vol[20, 20, 25]

    x = np.log(np.array([0.87, 1.00, 1.15]))
    true_peaks = np.array([-0.06, 0.0, 0.08, 0.50])
    ll_3 = -4.0 * (x[None, :] - true_peaks[:, None]) ** 2 + 1.5
    est = parabolic_peak_log_scale(x, ll_3, clip_lo=-0.24, clip_hi=0.26)
    assert np.allclose(est[:3], true_peaks[:3], atol=1e-6)
    assert np.isclose(est[3], 0.26, atol=1e-6)


def test_d5h_udpr_pentagon_and_core_metrics():
    n = 81
    c = 0.5 * (n - 1.0)
    ax = np.arange(n, dtype=np.float64) - c
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    # Build a synthetic flat-top 5-sided pentagonal bipyramid in voxel coordinates
    r_apothem_z = 8.0 * np.maximum(1.0 - np.abs(z) / 18.0, 0.0)
    inside = np.abs(z) <= 18.0
    for m in range(5):
        ang = 2.0 * np.pi * m / 5.0
        inside &= (x * np.cos(ang) + y * np.sin(ang)) <= r_apothem_z
    rho = np.where(inside, 1.0, 0.0).astype(np.float32)
    bundle = {
        "real_space_density": rho,
        "intensity": np.ones((n, n, n), dtype=np.float32),
        "attrs": {"coordinate_scale": 1.0},
    }
    res = measure_d5h_udpr_pentagon_and_core(bundle)
    assert res["cv_interior_core"] < 1e-4
    assert np.isclose(res["center_to_core_median"], 1.0, atol=1e-3)
    assert res["pentagon_m5_pct"] > 5.0
    assert 0.76 <= res["apothem_vertex_ratio"] <= 0.86

