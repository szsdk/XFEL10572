"""Evaluate paired (Pump ON vs Run-Matched Pump OFF) delay-resolved 3D NeoEMC + ModePhaser volumes.

Extracts sub-voxel continuous 3D reciprocal-space (from gas-separated ``intensity_emc_coherent``
outside the unmeasured central beamstop ``q >= 0.020 nm^-1``) and mass-normalized 3D real-space
electron-density shape observables across every delay window, benchmarked directly against the
independent disjoint ``OFF_nullA`` vs ``OFF_nullB`` empirical 3D noise floor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import polars as pl

from spb_pipeline.config import DEFAULT_CONFIG, load_config

EWALD_RAD_BIN4_PX = 8500.0
WAVELENGTH_NM = 0.20664032


def load_volume_bundle(h5_path: Path) -> dict:
    with h5py.File(h5_path, "r") as fh:
        data = {
            "intensity": fh["intensity"][:].astype(np.float32),
            "weight": fh["weight"][:].astype(np.float32),
            "attrs": {k: (v.decode() if isinstance(v, bytes) else v) for k, v in fh.attrs.items()},
        }
        for opt in ("intensity_pr_clean", "intensity_emc_coherent", "real_space_density"):
            if opt in fh:
                data[opt] = fh[opt][:].astype(np.float32)
    return data


def measure_3d_reciprocal_metrics(vol_bundle: dict) -> dict:
    # Prefer direct gas-subtracted 3D NeoEMC coherent intensity (free of central-hole ModePhaser extrapolation)
    vol = vol_bundle.get("intensity_emc_coherent", vol_bundle.get("intensity_pr_clean", vol_bundle["intensity"]))
    n = vol.shape[0]
    c = 0.5 * (n - 1.0)
    coord_scale = float(vol_bundle["attrs"]["coordinate_scale"])
    dq_nm = (1.0 / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)

    ax = (np.arange(n, dtype=np.float32) - np.float32(c)) * np.float32(dq_nm)
    qx, qy, qz = np.meshgrid(ax, ax, ax, indexing="ij")
    qp = np.hypot(qx, qy)
    qr = np.sqrt(qp * qp + qz * qz)

    # Normalize coherent core power in measured shell q in [0.021, 0.095] nm^-1 so total flux cancels
    core_shell = (qr >= 0.021) & (qr <= 0.095) & (vol > 0)
    norm_v = vol.astype(np.float64) / (float(vol[core_shell].mean()) + 1e-12)

    # 1. Equatorial slab |q_z| <= 0.007 nm^-1, q_perp in [0.020, 0.052] nm^-1
    eq_m = (np.abs(qz) <= 0.007) & (qp >= 0.020) & (qp <= 0.052)
    q_eq_rms = float(np.sqrt(np.sum(norm_v[eq_m] * (qp[eq_m] ** 2)) / (np.sum(norm_v[eq_m]) + 1e-12)))

    # 2. Meridional extent |q_z| in [0.020, 0.052], q_perp <= 0.018 nm^-1
    mer_m = (qp <= 0.018) & (np.abs(qz) >= 0.020) & (np.abs(qz) <= 0.052)
    q_mer_rms = float(np.sqrt(np.sum(norm_v[mer_m] * (qz[mer_m] ** 2)) / (np.sum(norm_v[mer_m]) + 1e-12)))

    # 3. Pyramidal facet X-cone profile outside equatorial central disk (|q_z| >= 0.011 nm^-1, q in [0.042, 0.100] nm^-1)
    alpha_deg = np.degrees(np.arctan2(np.abs(qz), qp + 1e-9))
    cone_band = (qr >= 0.042) & (qr <= 0.100) & (np.abs(qz) >= 0.011)
    facet_m = cone_band & (alpha_deg >= 15.0) & (alpha_deg <= 27.0)
    valley_m = cone_band & (alpha_deg >= 42.0) & (alpha_deg <= 75.0)
    i_facet = float(norm_v[facet_m].mean())
    i_valley = float(norm_v[valley_m].mean())
    facet_log_contrast = float(np.log((i_facet + 1e-6) / (i_valley + 1e-6)))

    ang_bins = np.linspace(13.0, 33.0, 41)
    ang_centers = 0.5 * (ang_bins[:-1] + ang_bins[1:])
    ang_prof = np.array([
        float(norm_v[cone_band & (alpha_deg >= ang_bins[b]) & (alpha_deg < ang_bins[b + 1])].mean())
        if np.any(cone_band & (alpha_deg >= ang_bins[b]) & (alpha_deg < ang_bins[b + 1]))
        else 0.0
        for b in range(len(ang_centers))
    ])
    w_pk = np.maximum(ang_prof - ang_prof.min(), 1e-9)
    facet_angle_deg = float(np.sum(ang_centers * w_pk) / np.sum(w_pk))

    # 4. Central oblate lobe triaxiality (for unconstrained IA bending / cross-sectional ellipticity check)
    lobe_m = (qr >= 0.020) & (qr <= 0.055) & (norm_v > 0)
    vals = norm_v[lobe_m]
    w_q = np.clip(vals - np.percentile(vals, 50.0), 0.0, None)
    pts = np.column_stack([qx[lobe_m], qy[lobe_m], qz[lobe_m]])
    quad = (pts * w_q[:, None]).T @ pts / (w_q.sum() + 1e-12)
    evals = np.sort(np.linalg.eigvalsh(quad))  # evals[0] (long axis) < evals[1] <= evals[2]
    eq_asymmetry = float((evals[2] - evals[1]) / (evals[2] + evals[1] + 1e-15))

    return {
        "dq_nm_inv": round(dq_nm, 6),
        "q_eq_rms_nm_inv": round(q_eq_rms, 6),
        "q_mer_rms_nm_inv": round(q_mer_rms, 6),
        "q_aspect_ratio": round(q_eq_rms / max(q_mer_rms, 1e-9), 4),
        "facet_cone_angle_deg": round(facet_angle_deg, 3),
        "facet_log_contrast": round(facet_log_contrast, 4),
        "lobe_eq_asymmetry": round(eq_asymmetry, 5),
    }


def measure_3d_real_space_metrics(vol_bundle: dict) -> dict:
    if "real_space_density" not in vol_bundle:
        return {}
    rho_raw = np.maximum(vol_bundle["real_space_density"].astype(np.float64), 0.0)
    supp = rho_raw > 0.0
    if not np.any(supp):
        return {}
    # Normalize by mean density inside compact support (immune to single-voxel r=0 beamstop internal ripple)
    rho = rho_raw / (float(rho_raw[supp].mean()) + 1e-12)

    n = rho.shape[0]
    c = 0.5 * (n - 1.0)
    coord_scale = float(vol_bundle["attrs"]["coordinate_scale"])
    dq_nm = (1.0 / coord_scale) / (EWALD_RAD_BIN4_PX * WAVELENGTH_NM)
    dx_nm = 1.0 / (n * dq_nm)

    tot = float(rho.sum())
    ax_nm = (np.arange(n, dtype=np.float64) - c) * dx_nm
    x, y, z = np.meshgrid(ax_nm, ax_nm, ax_nm, indexing="ij")
    rp = np.hypot(x, y)

    z0 = float(np.sum(rho * z) / tot)
    zc = z - z0
    z_rms = float(np.sqrt(np.sum(rho * (zc ** 2)) / tot))
    r_rms = float(np.sqrt(np.sum(rho * (rp ** 2)) / tot))
    L_gyr_nm = 5.2 * z_rms

    waist_m = np.abs(zc) <= 4.0
    D_waist_rms = float(np.sqrt(8.0 * np.sum(rho[waist_m] * (rp[waist_m] ** 2)) / (np.sum(rho[waist_m]) + 1e-12)))

    # Sub-voxel interpolated axial span where cross-sectional slice mass A(z) >= 8% of equatorial slice mass A(0)
    area_z = rho.sum(axis=(0, 1))
    a_eq = float(np.mean(area_z[n // 2 - 1 : n // 2 + 2]))
    thr = 0.08 * a_eq
    above_z = np.where(area_z >= thr)[0]
    if len(above_z) >= 2:
        i_lo, i_hi = int(above_z[0]), int(above_z[-1])
        z_lo = ax_nm[i_lo] - dx_nm * (area_z[i_lo] - thr) / max(area_z[i_lo] - area_z[max(i_lo - 1, 0)], 1e-9)
        z_hi = ax_nm[i_hi] + dx_nm * (area_z[i_hi] - thr) / max(area_z[i_hi] - area_z[min(i_hi + 1, n - 1)], 1e-9)
        L_area_nm = float(z_hi - z_lo)
    else:
        L_area_nm = 0.0

    # Proportional tip zone [0.30 * L_area, 0.46 * L_area] so both Au 30-100 and Au 20-70 sample true distal tips
    z_tip_lo = max(9.0, 0.30 * L_area_nm)
    z_tip_hi = max(z_tip_lo + 4.5, 0.46 * L_area_nm)
    tip_m = (np.abs(zc) >= z_tip_lo) & (np.abs(zc) <= z_tip_hi)
    if np.sum(rho[tip_m]) > 1e-9:
        D_tip_zone_rms = float(np.sqrt(8.0 * np.sum(rho[tip_m] * (rp[tip_m] ** 2)) / np.sum(rho[tip_m])))
    else:
        D_tip_zone_rms = 0.0
    tip_to_waist_ratio = D_tip_zone_rms / max(D_waist_rms, 1e-9)

    return {
        "dx_nm": round(dx_nm, 4),
        "L_area_nm": round(L_area_nm, 3),
        "L_gyr_nm": round(L_gyr_nm, 3),
        "z_rms_nm": round(z_rms, 3),
        "D_waist_rms_nm": round(D_waist_rms, 3),
        "D_tipzone_rms_nm": round(D_tip_zone_rms, 3),
        "real_aspect_gyr": round(z_rms / max(r_rms, 1e-9), 4),
        "real_aspect_area_D": round(L_area_nm / max(D_waist_rms, 1e-9), 4),
        "real_tip_to_waist_ratio": round(tip_to_waist_ratio, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = load_config(args.config)
    recon_root = cfg.reconstruction_dir / "neoemc_3d"
    out_dir = Path("analysis/delay_shape_dynamics/outputs")
    manifest = json.loads((out_dir / "selections_3d" / "manifest_3d_windows.json").read_text(encoding="utf-8"))

    rows = []
    na = load_volume_bundle(recon_root / "sz21_f10_20_OFF_nullA_pr_id5" / "reconstruction.h5")
    nb = load_volume_bundle(recon_root / "sz21_f10_20_OFF_nullB_pr_id5" / "reconstruction.h5")
    qa, ra = measure_3d_reciprocal_metrics(na), measure_3d_real_space_metrics(na)
    qb, rb = measure_3d_reciprocal_metrics(nb), measure_3d_real_space_metrics(nb)
    null_diff = {k: round(qa[k] - qb[k], 5) for k in qa} | {k: round(ra[k] - rb[k], 5) for k in ra}
    print("=== 3D DISJOINT OFF NULL-PAIR (OFF_nullA - OFF_nullB) NOISE FLOOR ===")
    for k, v in null_diff.items():
        print(f"  null d_{k}: {v:+.5f}")

    for info in manifest:
        wtag = info["window_tag"]
        b_on = load_volume_bundle(recon_root / f"sz21_{wtag}_ON_pr_id5" / "reconstruction.h5")
        b_off = load_volume_bundle(recon_root / f"sz21_{wtag}_OFF_pr_id5" / "reconstruction.h5")
        q_on, r_on = measure_3d_reciprocal_metrics(b_on), measure_3d_real_space_metrics(b_on)
        q_off, r_off = measure_3d_reciprocal_metrics(b_off), measure_3d_real_space_metrics(b_off)

        row = {
            "window_tag": wtag,
            "fluences": str(info["fluences"]),
            "delay_min_ps": info["delay_range_ps"][0],
            "delay_max_ps": info["delay_range_ps"][1],
            "frames_per_arm": info["total_frames_per_arm"],
        }
        for k in q_on:
            row[f"{k}_ON"] = q_on[k]
            row[f"{k}_OFF"] = q_off[k]
            row[f"d_{k}"] = round(q_on[k] - q_off[k], 5)
        for k in r_on:
            row[f"{k}_ON"] = r_on[k]
            row[f"{k}_OFF"] = r_off[k]
            row[f"d_{k}"] = round(r_on[k] - r_off[k], 5)

        ia_on_p = recon_root / f"sz21_{wtag}_ON_ia" / "reconstruction.h5"
        ia_off_p = recon_root / f"sz21_{wtag}_OFF_ia" / "reconstruction.h5"
        if ia_on_p.exists() and ia_off_p.exists():
            iq_on = measure_3d_reciprocal_metrics(load_volume_bundle(ia_on_p))
            iq_off = measure_3d_reciprocal_metrics(load_volume_bundle(ia_off_p))
            row["ia_eq_asym_ON"] = iq_on["lobe_eq_asymmetry"]
            row["ia_eq_asym_OFF"] = iq_off["lobe_eq_asymmetry"]
            row["d_ia_eq_asym"] = round(iq_on["lobe_eq_asymmetry"] - iq_off["lobe_eq_asymmetry"], 5)
        else:
            row["ia_eq_asym_ON"] = np.nan
            row["ia_eq_asym_OFF"] = np.nan
            row["d_ia_eq_asym"] = np.nan

        rows.append(row)
        print(
            f"\nWindow {wtag} (N={row['frames_per_arm']}/arm): "
            f"d_L_area={row.get('d_L_area_nm', np.nan):+.2f} nm, "
            f"d_D_waist={row.get('d_D_waist_rms_nm', np.nan):+.2f} nm, "
            f"d_AR_gyr={row.get('d_real_aspect_gyr', np.nan):+.3f}, "
            f"d_tip_ratio={row.get('d_real_tip_to_waist_ratio', np.nan):+.4f}, "
            f"d_facet_ang={row['d_facet_cone_angle_deg']:+.2f} deg, "
            f"d_ia_asym={row['d_ia_eq_asym']:+.4f}"
        )

    df_out = pl.DataFrame(rows)
    df_out.write_csv(out_dir / "delay_3d_reconstruction_metrics.csv")
    (out_dir / "delay_3d_null_floor.json").write_text(json.dumps(null_diff, indent=2), encoding="utf-8")
    print(f"\nSaved 3D delay metrics -> {out_dir / 'delay_3d_reconstruction_metrics.csv'}")


if __name__ == "__main__":
    main()
