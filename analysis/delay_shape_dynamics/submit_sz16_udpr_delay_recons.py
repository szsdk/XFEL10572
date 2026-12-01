"""Submit SZ-16-upgraded Paired Delay-Resolved True-D5h Pentagonal Uniform-Density Wide-q (483^3, d_min=3.66 nm)
3D NeoEMC + ModePhaser reconstructions across delay windows + disjoint OFF null controls + Split Halves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

import h5py
import numpy as np
import polars as pl

from spb_pipeline.config import DEFAULT_CONFIG, load_config

UDPR_DELAY_WINDOWS = [
    # (window_tag, sample_tag, fluences, d_min, d_max, pr_support_ref385)
    ("f10_20_d01_03ps", "bp30_100", [10.0, 20.0], 1.0, 3.0, 1400),
    ("f10_20_d04_10ps", "bp30_100", [10.0, 20.0], 4.0, 10.0, 1400),
    ("f10_20_d12_30ps", "bp30_100", [10.0, 20.0], 12.5, 30.0, 1400),
    ("f10_20_d50_1000ps", "bp30_100", [10.0, 20.0], 50.0, 1000.0, 1400),
    ("f100_d01_10ps", "bp30_100", [100.0], 1.0, 10.0, 1400),
    ("f100_d15_92300ps", "bp30_100", [100.0], 15.0, 92300.0, 1400),
    ("bp20_f100_200_d01_05ps", "bp20_70", [100.0, 200.0], 1.0, 5.0, 880),
    ("bp20_f100_200_d10_92500ps", "bp20_70", [100.0, 200.0], 10.0, 92500.0, 880),
]


def select_sz16_matched_pair(
    df: pl.DataFrame,
    sample_tag: str,
    fluences: list[float],
    d_min: float,
    d_max: float,
    cap_per_cz_bin: int = 180,
    seed: int = 20261119,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Select exact run-matched, 3D-orientation-quintile-matched (cz_bin_3d) ON and OFF SZ-16 monomer subsets."""
    rng = np.random.default_rng(seed)
    pool = df.filter(
        pl.col("is_sz16_monomer")
        & pl.col("laser_fluence_mj_cm2").is_in(fluences)
        & (pl.col("delay_ps") >= d_min)
        & (pl.col("delay_ps") <= d_max)
    )
    if sample_tag == "bp20_70":
        pool = pool.filter((~pl.col("run").is_between(45, 67)) | (pl.col("mod12") != 4))

    pool = pool.with_columns(
        quality_score=pl.col("ph_r31_250").log10() + 3.0 * pl.col("monomer_fit_resid") + 2.0 * pl.col("aniso_ll_per_ph")
    )

    on_pool = pool.filter(pl.col("pump_laser_on"))
    off_pool = pool.filter(~pl.col("pump_laser_on"))

    avail_on = [on_pool.filter(pl.col("cz_bin_3d") == b).height for b in range(5)]
    avail_off = [off_pool.filter(pl.col("cz_bin_3d") == b).height for b in range(5)]
    side_mean = max(15, int(round(1.45 * np.mean([min(avail_on[b], avail_off[b]) for b in range(4)]))))
    bin_targets = [
        min(cap_per_cz_bin if b < 4 else min(cap_per_cz_bin, side_mean), avail_on[b], avail_off[b])
        for b in range(5)
    ]
    if sum(bin_targets) < 50:
        raise ValueError(f"Insufficient SZ-16 matched monomers ({bin_targets}) for [{d_min}, {d_max}] at {fluences}")

    on_parts, off_parts = [], []
    for b in range(5):
        per_bin = bin_targets[b]
        sub_on = on_pool.filter(pl.col("cz_bin_3d") == b)
        sub_off = off_pool.filter(pl.col("cz_bin_3d") == b)

        # Rank within azimuthal sectors by SZ-16 high-q SNR + monomer fit quality (never shape!)
        sub_on = (
            sub_on.with_columns(
                phi_rank=pl.col("quality_score").rank("ordinal", descending=True).over("phi_bin_3d")
            )
            .sort(["phi_rank", "phi_bin_3d"])
            .head(per_bin)
        )
        on_parts.append(sub_on.select(pool.columns))

        # Match OFF to ON's exact per-run counts inside cz_bin_3d=b, ranking by quality_score within azimuth
        run_targets = sub_on.group_by("run").len()
        picked_off_ids: set[int] = set()
        off_chosen = []
        for r_row in run_targets.iter_rows(named=True):
            r_id, want = int(r_row["run"]), int(r_row["len"])
            cand = sub_off.filter(pl.col("run") == r_id)
            if cand.height > 0:
                take = min(want, cand.height)
                sel_c = (
                    cand.with_columns(
                        prk=pl.col("quality_score").rank("ordinal", descending=True).over("phi_bin_3d")
                    )
                    .sort(["prk", "phi_bin_3d"])
                    .head(take)
                    .select(pool.columns)
                )
                off_chosen.append(sel_c)
                picked_off_ids.update(sel_c["frame_id"].to_list())
        cur_off = pl.concat(off_chosen, how="vertical") if off_chosen else sub_off.head(0).select(pool.columns)
        if cur_off.height < per_bin:
            rem_cand = sub_off.filter(~pl.col("frame_id").is_in(list(picked_off_ids)))
            need = per_bin - cur_off.height
            extra = (
                rem_cand.with_columns(
                    prk=pl.col("quality_score").rank("ordinal", descending=True).over("phi_bin_3d")
                )
                .sort(["prk", "phi_bin_3d"])
                .head(need)
                .select(pool.columns)
            )
            cur_off = pl.concat([cur_off, extra], how="vertical")
        off_parts.append(cur_off)

    on_sel = pl.concat(on_parts, how="vertical").sort(["cz_bin_3d", "phi_bin_3d", "ph_r31_250"]).with_columns(
        split_half=(pl.int_range(0, pl.len()) % 2) + 1
    ).sort(["run", "emc_id"])
    off_sel = pl.concat(off_parts, how="vertical").sort(["cz_bin_3d", "phi_bin_3d", "ph_r31_250"]).with_columns(
        split_half=(pl.int_range(0, pl.len()) % 2) + 1
    ).sort(["run", "emc_id"])

    info = {
        "fluences": fluences,
        "delay_range_ps": [d_min, d_max],
        "cz_bin_3d_counts": bin_targets,
        "total_frames_per_arm": int(on_sel.height),
        "runs_on": int(on_sel["run"].n_unique()),
        "runs_off": int(off_sel["run"].n_unique()),
        "core_photons_on_M": round(float(on_sel["ph_r31_250"].sum()) / 1e6, 2),
        "core_photons_off_M": round(float(off_sel["ph_r31_250"].sum()) / 1e6, 2),
        "hiq_photons_on_k": round(float(on_sel["hiq_coh_photons"].sum()) / 1e3, 1),
        "hiq_photons_off_k": round(float(off_sel["hiq_coh_photons"].sum()) / 1e3, 1),
        "ph_median_on": round(float(on_sel["ph_r31_250"].median()), 1),
        "ph_median_off": round(float(off_sel["ph_r31_250"].median()), 1),
    }
    return on_sel, off_sel, info


def write_udpr_selection(df: pl.DataFrame, sel_dir: Path, meta: dict) -> Path:
    sel_dir.mkdir(parents=True, exist_ok=True)
    fl = df["fluence_3d"].to_numpy().astype(np.float64)
    fl = np.where(np.isfinite(fl) & (fl > 0), fl, 1.0)
    fl /= fl.mean()
    sel_path = sel_dir / "selection.parquet"
    pl.DataFrame({
        "hit_id": df["frame_id"].cast(pl.UInt64),
        "fluence_scale": fl,
    }).write_parquet(sel_path, compression="zstd", compression_level=3)
    df.write_parquet(sel_dir / "selection_metadata.parquet", compression="zstd", compression_level=3)
    (sel_dir / "selection_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return sel_path


def submit_udpr_3d_job(
    *,
    repo_dir: Path,
    config_path: Path,
    recon_root: Path,
    selection_path: Path,
    label: str,
    pr_support: int = 1400,
    rmax: float = 480.0,
    grid_extent: int = 485,
    iterations: int = 50,
    seed: int = 333,
) -> tuple[str | None, str, Path]:
    out_dir = recon_root / label
    out_h5 = out_dir / "reconstruction.h5"
    if out_h5.exists():
        try:
            with h5py.File(out_h5, "r") as fh:
                if int(fh.attrs.get("iteration", 0)) >= iterations and bool(fh.attrs.get("pr_uniform_density", False)):
                    print(f"  [cached] D5h-UDPR 3D recon {label} already complete.", flush=True)
                    return None, label, out_h5
        except Exception:
            pass

    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = out_dir / "job.sh"
    log_path = out_dir / "slurm.out"
    log_path.unlink(missing_ok=True)
    script_path.write_text(
        f"""#!/usr/bin/env bash
#SBATCH --job-name={label[:32]}
#SBATCH --partition=allgpu,upex
#SBATCH --constraint="GPU,A6000|V100-SXM2-32GB|A100|V100"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=72G
#SBATCH --time=00:50:00
#SBATCH --output={log_path}

set -euo pipefail
cd "{repo_dir}"
source /etc/profile.d/modules.sh
module load maxwell openmpi/5.0.3
export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-4}}
export PYTHONPATH="{repo_dir}:{repo_dir / 'src'}:{repo_dir / 'analysis/representative_3d_reconstruction'}:${{PYTHONPATH:-}}"

"{repo_dir / '.venv/bin/python'}" "{repo_dir / 'analysis/representative_3d_reconstruction/run_neoemc_3d.py'}" \\
  "{selection_path}" \\
  --config "{config_path}" \\
  --label "{label}" \\
  --iterations {iterations} \\
  --beta-start 0.00035 \\
  --beta-multiplier 1.38 \\
  --beta-interval 3 \\
  --beta-max 0.08 \\
  --quaternion-division 6 \\
  --quaternion-division-improve-interval 9 \\
  --quaternion-division-max 11 \\
  --fluence-update-after 5 \\
  --minimum-detector-radius 31.0 \\
  --maximum-detector-radius {rmax} \\
  --grid-extent {grid_extent} \\
  --sym-type ID5 \\
  --sym-burnin-iters 18 \\
  --lock-selection-fluence \\
  --pr-assist \\
  --pr-start-iter 25 \\
  --pr-interval 5 \\
  --pr-num-support {pr_support} \\
  --pr-dm-steps 60 \\
  --pr-er-steps 40 \\
  --pr-strength 0.22 \\
  --pr-outer-boost 0.10 \\
  --pr-shrinkwrap-sigma 0.68 \\
  --pr-uniform-density \\
  --pr-uniform-band 0.10 \\
  --pr-uniform-pull 0.75 \\
  --seed {seed}
""",
        encoding="utf-8",
    )
    script_path.chmod(0o755)
    res = subprocess.run(["sbatch", "--parsable", str(script_path)], check=True, capture_output=True, text=True)
    jid = res.stdout.strip().split(";")[0]
    print(f"  Submitted D5h-UDPR 483^3 recon {label} -> Slurm {jid}", flush=True)
    return jid, label, out_h5


def build_disjoint_null_pair(df: pl.DataFrame, sample_tag: str, fluences: list[float], cap_per_bin: int, seed: int):
    rng = np.random.default_rng(seed)
    pool = df.filter(
        pl.col("is_sz16_monomer")
        & pl.col("laser_fluence_mj_cm2").is_in(fluences)
        & (~pl.col("pump_laser_on"))
    )
    if sample_tag == "bp20_70":
        pool = pool.filter((~pl.col("run").is_between(45, 67)) | (pl.col("mod12") != 4))
    pool = pool.with_columns(
        quality_score=pl.col("ph_r31_250").log10() + 3.0 * pl.col("monomer_fit_resid") + 2.0 * pl.col("aniso_ll_per_ph")
    )
    side_half = max(15, int(round(1.45 * np.mean([pool.filter(pl.col("cz_bin_3d") == b).height // 2 for b in range(4)]))))
    na_parts, nb_parts = [], []
    for b in range(5):
        sub = (
            pool.filter(pl.col("cz_bin_3d") == b)
            .with_columns(prk=pl.col("quality_score").rank("ordinal", descending=True).over("phi_bin_3d"))
            .sort(["prk", "phi_bin_3d"])
        )
        n_take = min(cap_per_bin if b < 4 else min(cap_per_bin, side_half), sub.height // 2)
        top2 = sub.head(2 * n_take)
        # Interleave across azimuth + brightness so both null halves come from identical run/orientation/SNR distributions
        top2 = top2.sort(["phi_bin_3d", "ph_r31_250"])
        idx = np.arange(top2.height)
        na_parts.append(top2.filter(pl.Series((idx % 2) == 0)))
        nb_parts.append(top2.filter(pl.Series((idx % 2) == 1)))
    return pl.concat(na_parts, how="vertical").sort(["run", "emc_id"]), pl.concat(nb_parts, how="vertical").sort(["run", "emc_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cap-per-cz-bin", type=int, default=180)
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parents[2]
    config_abs = (repo_dir / args.config).resolve() if not args.config.is_absolute() else args.config.resolve()
    cfg = load_config(config_abs)
    recon_root = cfg.reconstruction_dir / "neoemc_3d"
    sel_root = repo_dir / "analysis/delay_shape_dynamics/outputs/selections_udpr_3d"
    sel_root.mkdir(parents=True, exist_ok=True)

    dfs = {
        "bp30_100": pl.read_parquet(repo_dir / "analysis/delay_shape_dynamics/outputs/bp30_100_sz16_enriched.parquet"),
        "bp20_70": pl.read_parquet(repo_dir / "analysis/delay_shape_dynamics/outputs/bp20_70_sz16_enriched.parquet"),
    }

    jobs = []
    manifest = []

    for idx, (wtag, stag, fluences, d_min, d_max, pr_supp) in enumerate(UDPR_DELAY_WINDOWS):
        on_df, off_df, info = select_sz16_matched_pair(
            dfs[stag], stag, fluences, d_min, d_max, cap_per_cz_bin=args.cap_per_cz_bin, seed=20261119 + idx * 19
        )
        info["window_tag"] = wtag
        info["sample_tag"] = stag
        info["pr_support"] = pr_supp
        manifest.append(info)
        print(
            f"UDPR Window {wtag} ({stag}): {info['total_frames_per_arm']} frames/arm "
            f"({info['core_photons_on_M']}M ph, hi-q {info['hiq_photons_on_k']}k ph) {info['cz_bin_3d_counts']}",
            flush=True,
        )

        sel_on = write_udpr_selection(on_df, sel_root / f"sz21_udpr_{wtag}_ON", {**info, "arm": "ON"})
        sel_off = write_udpr_selection(off_df, sel_root / f"sz21_udpr_{wtag}_OFF", {**info, "arm": "OFF"})

        jobs.append(submit_udpr_3d_job(
            repo_dir=repo_dir, config_path=config_abs, recon_root=recon_root,
            selection_path=sel_on, label=f"sz21_udpr_{wtag}_ON", pr_support=pr_supp, seed=401 + idx,
        ))
        jobs.append(submit_udpr_3d_job(
            repo_dir=repo_dir, config_path=config_abs, recon_root=recon_root,
            selection_path=sel_off, label=f"sz21_udpr_{wtag}_OFF", pr_support=pr_supp, seed=401 + idx,
        ))

        # Gold-Standard Split Halves on the key 50-1000 ps Waist-Swelling window to certify sub-4 nm resolution!
        if wtag == "f10_20_d50_1000ps":
            for arm_name, arm_df in [("ON", on_df), ("OFF", off_df)]:
                for h in (1, 2):
                    hdf = arm_df.filter(pl.col("split_half") == h).sort(["run", "emc_id"])
                    sel_h = write_udpr_selection(hdf, sel_root / f"sz21_udpr_{wtag}_{arm_name}_half{h}", {"arm": f"{arm_name}_h{h}", "frames": hdf.height})
                    jobs.append(submit_udpr_3d_job(
                        repo_dir=repo_dir, config_path=config_abs, recon_root=recon_root,
                        selection_path=sel_h, label=f"sz21_udpr_{wtag}_{arm_name}_half{h}",
                        pr_support=pr_supp, seed=600 + 10 * h + (1 if arm_name == "ON" else 2),
                    ))

    # Disjoint OFF_nullA vs OFF_nullB controls for BOTH Au 30-100 AND Au 20-70!
    na30, nb30 = build_disjoint_null_pair(dfs["bp30_100"], "bp30_100", [10.0, 20.0], cap_per_bin=160, seed=88881)
    s_na30 = write_udpr_selection(na30, sel_root / "sz21_udpr_f10_20_OFF_nullA", {"arm": "OFF_nullA", "frames": na30.height})
    s_nb30 = write_udpr_selection(nb30, sel_root / "sz21_udpr_f10_20_OFF_nullB", {"arm": "OFF_nullB", "frames": nb30.height})
    jobs.append(submit_udpr_3d_job(repo_dir=repo_dir, config_path=config_abs, recon_root=recon_root, selection_path=s_na30, label="sz21_udpr_f10_20_OFF_nullA", pr_support=1400, seed=801))
    jobs.append(submit_udpr_3d_job(repo_dir=repo_dir, config_path=config_abs, recon_root=recon_root, selection_path=s_nb30, label="sz21_udpr_f10_20_OFF_nullB", pr_support=1400, seed=802))

    na20, nb20 = build_disjoint_null_pair(dfs["bp20_70"], "bp20_70", [100.0, 200.0], cap_per_bin=120, seed=88882)
    s_na20 = write_udpr_selection(na20, sel_root / "sz21_udpr_bp20_OFF_nullA", {"arm": "bp20_OFF_nullA", "frames": na20.height})
    s_nb20 = write_udpr_selection(nb20, sel_root / "sz21_udpr_bp20_OFF_nullB", {"arm": "bp20_OFF_nullB", "frames": nb20.height})
    jobs.append(submit_udpr_3d_job(repo_dir=repo_dir, config_path=config_abs, recon_root=recon_root, selection_path=s_na20, label="sz21_udpr_bp20_OFF_nullA", pr_support=880, seed=803))
    jobs.append(submit_udpr_3d_job(repo_dir=repo_dir, config_path=config_abs, recon_root=recon_root, selection_path=s_nb20, label="sz21_udpr_bp20_OFF_nullB", pr_support=880, seed=804))

    (sel_root / "manifest_udpr_3d_windows.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    active = [j for j in jobs if j[0] is not None]
    if active:
        jids = [j[0] for j in active if j[0] is not None]
        t0 = time.time()
        while True:
            res = subprocess.run(["squeue", "-h", "-j", ",".join(jids), "-o", "%i %T %M"], capture_output=True, text=True)
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if not lines:
                break
            st_counts: dict[str, int] = {}
            for ln in lines:
                st = ln.split()[1]
                st_counts[st] = st_counts.get(st, 0) + 1
            print(f"[{time.time() - t0:5.1f}s] Active D5h-UDPR 483^3 jobs ({len(lines)}/{len(jids)}): {st_counts}", flush=True)
            time.sleep(10.0)

    missing = [lbl for _, lbl, h5p in jobs if not h5p.exists()]
    if missing:
        raise RuntimeError(f"Missing D5h-UDPR 3D reconstructions: {missing}")
    print(f"All {len(jobs)} SZ-16 D5h-UDPR 483^3 delay reconstructions completed successfully!", flush=True)


if __name__ == "__main__":
    main()
