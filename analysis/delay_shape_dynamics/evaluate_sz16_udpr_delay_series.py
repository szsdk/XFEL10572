"""Evaluate SZ-16-upgraded True-D5h Pentagonal Uniform-Density Wide-q (483^3, d_min=3.66 nm)
delay-resolved 3D reconstructions, including 5-sided pentagonal waist modulation m_5(Delta t),
core bulk homogeneity CV_core, sub-4 nm Gold-Standard Split-Half resolution, and high-q damping."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import polars as pl
from scipy.ndimage import binary_erosion, map_coordinates

REPO_DIR = Path(__file__).resolve().parents[2]
if str(REPO_DIR / "analysis/representative_3d_reconstruction") not in sys.path:
    sys.path.insert(0, str(REPO_DIR / "analysis/representative_3d_reconstruction"))

from analysis.delay_shape_dynamics.evaluate_3d_delay_series import (  # noqa: E402
    EWALD_RAD_BIN4_PX,
    WAVELENGTH_NM,
    load_volume_bundle,
    measure_3d_real_space_metrics,
    measure_3d_reciprocal_metrics,
)
from evaluate_highres_and_update_package import compute_coherent_meridional_correlations  # noqa: E402
from evaluate_pr_assist import compute_3d_voxel_split_half_cc  # noqa: E402
from evaluate_wideq_and_update_package import align_id5_fast, find_threshold_crossing  # noqa: E402
from spb_pipeline.config import DEFAULT_CONFIG, load_config  # noqa: E402


def measure_d5h_udpr_pentagon_and_core(vol_bundle: dict) -> dict:
    """Measure SZ-16 interior core homogeneity CV_core and 5-sided pentagonal waist modulation m_5."""
    rho = np.maximum(vol_bundle["real_space_density"].astype(np.float64), 0.0)
    n = rho.shape[0]
    c = 0.5 * (n - 1.0)
    ic = n // 2
    coord_scale = float(vol_bundle["attrs"]["coordinate_scale"])
    dq_nm = (1.0 / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
    dx_nm = 1.0 / (n * dq_nm)

    peak = float(rho.max())
    supp = rho > (0.015 * max(peak, 1e-12))
    st_grid = np.indices((3, 3, 3)) - 1
    struct_18 = (st_grid[0] ** 2 + st_grid[1] ** 2 + st_grid[2] ** 2) <= 2
    core = binary_erosion(supp, structure=struct_18, iterations=1)
    core_vals = rho[core] if np.any(core) else rho[supp]
    core_med = float(np.median(core_vals)) if len(core_vals) else 1.0
    cv_core = float(np.std(core_vals) / (np.mean(core_vals) + 1e-12)) if len(core_vals) else 0.0
    center_ratio = float(rho[ic, ic, ic] / (core_med + 1e-12))

    # Support tip-to-tip span at 0.50 * core_med (exact sub-voxel faceted boundary on flat-top uniform object!)
    rho_norm = rho / (core_med + 1e-12)
    z_prof = rho_norm.max(axis=(0, 1))
    above = np.where(z_prof >= 0.50)[0]
    if len(above) >= 2:
        i0, i1 = int(above[0]), int(above[-1])
        ax_nm = (np.arange(n, dtype=np.float64) - c) * dx_nm
        z_lo = ax_nm[i0] - dx_nm * (z_prof[i0] - 0.50) / max(z_prof[i0] - z_prof[max(i0 - 1, 0)], 1e-9)
        z_hi = ax_nm[i1] + dx_nm * (z_prof[i1] - 0.50) / max(z_prof[i1] - z_prof[min(i1 + 1, n - 1)], 1e-9)
        L_halfmax_nm = float(z_hi - z_lo)
    else:
        L_halfmax_nm = 0.0

    # Equatorial pentagon 0.5-contour R(phi) averaged over central 3-slice waist slab [ic-1 .. ic+1]
    eq_norm = rho_norm[:, :, ic - 1 : ic + 2].mean(axis=2)
    th = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    rg = np.linspace(2.0, 16.0, 561)
    rc = np.zeros_like(th)
    for i, t in enumerate(th):
        pr = map_coordinates(eq_norm, np.vstack([c + rg * np.cos(t), c + rg * np.sin(t)]), order=1)
        idx = np.where(pr >= 0.50)[0]
        if len(idx):
            k = int(idx[-1])
            if k + 1 < len(rg):
                frac = (pr[k] - 0.50) / max(pr[k] - pr[k + 1], 1e-9)
                rc[i] = (rg[k] + frac * (rg[k + 1] - rg[k])) * dx_nm
            else:
                rc[i] = rg[k] * dx_nm

    r_mean = float(np.mean(rc)) + 1e-12
    m5_pct = float(200.0 * np.abs(np.mean(rc * np.exp(-1j * 5 * th))) / r_mean)
    r_apothem = float(np.min(rc))
    r_vertex = float(np.max(rc))
    apothem_vertex_ratio = r_apothem / max(r_vertex, 1e-9)

    # Also measure outer high-q coherent diffraction ratio q in [0.145, 0.255] vs [0.024, 0.095] nm^-1
    coh = vol_bundle.get("intensity_emc_coherent", vol_bundle["intensity"]).astype(np.float64)
    ax_q = (np.arange(n, dtype=np.float64) - c) * dq_nm
    qx, qy, qz = np.meshgrid(ax_q, ax_q, ax_q, indexing="ij")
    qr = np.sqrt(qx * qx + qy * qy + qz * qz)
    low_q = (qr >= 0.024) & (qr <= 0.095) & (coh > 0)
    hi_q = (qr >= 0.145) & (qr <= 0.255) & (coh > 0)
    if np.any(low_q) and np.any(hi_q):
        hiq_log_ratio = float(np.log((coh[hi_q].mean() + 1e-9) / (coh[low_q].mean() + 1e-9)))
    else:
        hiq_log_ratio = 0.0

    return {
        "cv_interior_core": round(cv_core, 5),
        "center_to_core_median": round(center_ratio, 4),
        "L_halfmax_nm": round(L_halfmax_nm, 3),
        "D_eq_contour_mean_nm": round(2.0 * r_mean, 3),
        "D_eq_circum_nm": round(2.0 * r_vertex, 3),
        "pentagon_m5_pct": round(m5_pct, 3),
        "apothem_vertex_ratio": round(apothem_vertex_ratio, 4),
        "hiq_3d_log_ratio": round(hiq_log_ratio, 5),
    }


def evaluate_split_half_pair(recon_root: Path, base_label: str) -> dict:
    b1 = load_volume_bundle(recon_root / f"{base_label}_half1" / "reconstruction.h5")
    b2 = load_volume_bundle(recon_root / f"{base_label}_half2" / "reconstruction.h5")
    cs = float(b1["attrs"]["coordinate_scale"])
    v1_pr = b1["intensity_pr_clean"]
    v2_pr_al, inner_cc, _ = align_id5_fast(v1_pr, b2["intensity_pr_clean"])
    vox_cc = compute_3d_voxel_split_half_cc(v1_pr, b1["weight"], v2_pr_al, b2["weight"], cs, step_vox=6.0)
    mer_cc = compute_coherent_meridional_correlations(v1_pr, b1["weight"], v2_pr_al, b2["weight"], cs, step_vox=6.0)
    _, d_vox_ccstar50 = find_threshold_crossing(vox_cc["q_nm_inv"].to_numpy(), vox_cc["voxel_cc_star"].to_numpy(), 0.50)
    _, d_vox_cc143 = find_threshold_crossing(vox_cc["q_nm_inv"].to_numpy(), vox_cc["voxel_cc_half"].to_numpy(), 0.143)
    _, d_mer_ccstar50 = find_threshold_crossing(mer_cc["q_nm_inv"].to_numpy(), mer_cc["id5_cc_star"].to_numpy(), 0.50)
    p1 = measure_d5h_udpr_pentagon_and_core(b1)
    p2 = measure_d5h_udpr_pentagon_and_core(b2)
    return {
        "inner_align_cc": round(float(inner_cc), 4),
        "d_vox_ccstar50_nm": round(float(d_vox_ccstar50), 2),
        "d_vox_cc143_nm": round(float(d_vox_cc143), 2),
        "d_merid_ccstar50_nm": round(float(d_mer_ccstar50), 2),
        "half1_m5_pct": p1["pentagon_m5_pct"],
        "half2_m5_pct": p2["pentagon_m5_pct"],
        "half_diff_L_halfmax_nm": round(p1["L_halfmax_nm"] - p2["L_halfmax_nm"], 3),
        "half_diff_D_eq_nm": round(p1["D_eq_contour_mean_nm"] - p2["D_eq_contour_mean_nm"], 3),
    }


def eval_full_metrics(b: dict) -> dict:
    return (
        measure_3d_reciprocal_metrics(b)
        | measure_3d_real_space_metrics(b)
        | measure_d5h_udpr_pentagon_and_core(b)
    )


def _eval_label(args_tuple: tuple[Path, str]) -> tuple[str, dict]:
    recon_root, lbl = args_tuple
    return lbl, eval_full_metrics(load_volume_bundle(recon_root / lbl / "reconstruction.h5"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = load_config(args.config)
    recon_root = cfg.reconstruction_dir / "neoemc_3d"
    out_dir = REPO_DIR / "analysis/delay_shape_dynamics/outputs"
    manifest = json.loads((out_dir / "selections_udpr_3d" / "manifest_udpr_3d_windows.json").read_text(encoding="utf-8"))

    labels_needed = [
        "sz21_f10_20_OFF_nullA_pr_id5",
        "sz21_f10_20_OFF_nullB_pr_id5",
        "sz21_udpr_f10_20_OFF_nullA",
        "sz21_udpr_f10_20_OFF_nullB",
        "sz21_udpr_bp20_OFF_nullA",
        "sz21_udpr_bp20_OFF_nullB",
    ]
    for info in manifest:
        wtag = info["window_tag"]
        labels_needed.append(f"sz21_udpr_{wtag}_ON")
        labels_needed.append(f"sz21_udpr_{wtag}_OFF")

    with ProcessPoolExecutor(max_workers=6) as pool:
        metrics_map = dict(pool.map(_eval_label, [(recon_root, lbl) for lbl in labels_needed]))

    # 1. Compare old positivity-only null floor vs new SZ-16 D5h-UDPR null floors!
    old_na = metrics_map["sz21_f10_20_OFF_nullA_pr_id5"]
    old_nb = metrics_map["sz21_f10_20_OFF_nullB_pr_id5"]
    old_null = {k: round(old_na[k] - old_nb[k], 5) for k in old_na}

    na30 = metrics_map["sz21_udpr_f10_20_OFF_nullA"]
    nb30 = metrics_map["sz21_udpr_f10_20_OFF_nullB"]
    null30 = {k: round(na30[k] - nb30[k], 5) for k in na30}

    na20 = metrics_map["sz21_udpr_bp20_OFF_nullA"]
    nb20 = metrics_map["sz21_udpr_bp20_OFF_nullB"]
    null20 = {k: round(na20[k] - nb20[k], 5) for k in na20}

    print("=== OLD POSITIVITY-PR (385^3) vs NEW SZ-16 D5h-UDPR (483^3) NULL NOISE FLOOR ===")
    for k in ("L_halfmax_nm", "L_area_nm", "D_eq_contour_mean_nm", "D_waist_rms_nm", "pentagon_m5_pct", "facet_cone_angle_deg", "hiq_3d_log_ratio"):
        print(f"  {k:24s}: old_PR={old_null[k]:+8.4f}  |  new_D5h_UDPR_Au30={null30[k]:+8.4f}  |  new_D5h_UDPR_Au20={null20[k]:+8.4f}")
    print(f"  Core CV_core: old_PR={old_na['cv_interior_core']:.4f} -> new_D5h_UDPR={na30['cv_interior_core']:.4f} (center/core={na30['center_to_core_median']:.3f})")

    # 2. Evaluate Split-Half validation on 50-1000 ps ON and OFF
    split_summary = {
        "f10_20_d50_1000ps_ON": evaluate_split_half_pair(recon_root, "sz21_udpr_f10_20_d50_1000ps_ON"),
        "f10_20_d50_1000ps_OFF": evaluate_split_half_pair(recon_root, "sz21_udpr_f10_20_d50_1000ps_OFF"),
    }
    print("\n=== GOLD-STANDARD SPLIT-HALF VALIDATION ON DELAY WINDOW (50-1000 ps) ===")
    print(json.dumps(split_summary, indent=2))

    # 3. Evaluate all 8 paired delay windows
    rows = []
    for info in manifest:
        wtag = info["window_tag"]
        m_on = metrics_map[f"sz21_udpr_{wtag}_ON"]
        m_off = metrics_map[f"sz21_udpr_{wtag}_OFF"]
        row = {
            "window_tag": wtag,
            "sample_tag": info["sample_tag"],
            "fluences": str(info["fluences"]),
            "delay_min_ps": info["delay_range_ps"][0],
            "delay_max_ps": info["delay_range_ps"][1],
            "frames_per_arm": info["total_frames_per_arm"],
            "core_photons_on_M": info["core_photons_on_M"],
            "hiq_photons_on_k": info["hiq_photons_on_k"],
        }
        for k in m_on:
            row[f"{k}_ON"] = m_on[k]
            row[f"{k}_OFF"] = m_off[k]
            row[f"d_{k}"] = round(m_on[k] - m_off[k], 5)
        rows.append(row)
        print(
            f"\nUDPR Window {wtag:26s} (N={row['frames_per_arm']:3d}/arm, CV_core={row['cv_interior_core_ON']:.4f}): "
            f"d_L_hm={row['d_L_halfmax_nm']:+6.2f} nm, d_D_eq={row['d_D_eq_contour_mean_nm']:+6.2f} nm, "
            f"d_m5_pent={row['d_pentagon_m5_pct']:+6.2f}% ({row['pentagon_m5_pct_OFF']:.1f}%->{row['pentagon_m5_pct_ON']:.1f}%), "
            f"d_facet={row['d_facet_cone_angle_deg']:+5.2f} deg, d_hiq={row['d_hiq_3d_log_ratio']:+6.3f}"
        )

    pl.DataFrame(rows).write_csv(out_dir / "delay_3d_udpr_metrics.csv")
    bundle_json = {
        "old_positivity_pr_null_floor": old_null,
        "old_positivity_pr_core_cv": old_na["cv_interior_core"],
        "old_positivity_pr_center_spike": old_na["center_to_core_median"],
        "new_udpr_au30_null_floor": null30,
        "new_udpr_au30_core_cv": na30["cv_interior_core"],
        "new_udpr_au30_center_spike": na30["center_to_core_median"],
        "new_udpr_au30_off_m5_pct": na30["pentagon_m5_pct"],
        "new_udpr_au20_null_floor": null20,
        "new_udpr_au20_core_cv": na20["cv_interior_core"],
        "split_half_validation": split_summary,
    }
    (out_dir / "delay_3d_udpr_validation.json").write_text(json.dumps(bundle_json, indent=2), encoding="utf-8")
    print(f"\nSaved SZ-16 D5h-UDPR 3D delay metrics -> {out_dir / 'delay_3d_udpr_metrics.csv'}")


if __name__ == "__main__":
    main()
