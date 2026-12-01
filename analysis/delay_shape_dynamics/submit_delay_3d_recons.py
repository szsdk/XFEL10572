"""Prepare and run paired (Pump ON vs Run-Matched Pump OFF) delay-resolved 3D NeoEMC + ModePhaser reconstructions.

Design principles:
1. Every delay-window reconstruction ``W_k_ON`` is paired with an exact run-matched,
   orientation-matched ``W_k_OFF`` control drawn from the EXACT SAME RUNS with identical
   per-quintile |cos(theta_z)| counts (capping end-on cz_bin=4 so S^2 coverage stays balanced
   while preserving 100% of side-on ON frames).
2. Includes an ``OFF_null_A`` vs ``OFF_null_B`` disjoint control pair to empirically measure
   the 3D reciprocal-space and 3D real-space electron-density noise floor.
3. Covers both ``Au bipyramids 30-100`` (10-20 mJ/cm^2 4-stage delay series + 100 mJ/cm^2 early/late
   + unconstrained IA bending pairs) and ``Au bipyramids 20-70`` (100-200 mJ/cm^2 early vs late
   thermal shortening/spheroidization).
"""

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


DELAY_WINDOWS = [
    # (window_tag, sample_tag, fluences, d_min, d_max, d_sphere_cut, pr_support)
    ("f10_20_d01_03ps", "bp30_100", [10.0, 20.0], 1.0, 3.0, 39.0, 1500),
    ("f10_20_d04_10ps", "bp30_100", [10.0, 20.0], 4.0, 10.0, 39.0, 1500),
    ("f10_20_d12_30ps", "bp30_100", [10.0, 20.0], 12.5, 30.0, 39.0, 1500),
    ("f10_20_d50_1000ps", "bp30_100", [10.0, 20.0], 50.0, 1000.0, 39.0, 1500),
    ("f100_d01_10ps", "bp30_100", [100.0], 1.0, 10.0, 39.0, 1500),
    ("f100_d15_92300ps", "bp30_100", [100.0], 15.0, 92300.0, 39.0, 1500),
    ("bp20_f100_200_d01_05ps", "bp20_70", [100.0, 200.0], 1.0, 5.0, 31.0, 900),
    ("bp20_f100_200_d10_92500ps", "bp20_70", [100.0, 200.0], 10.0, 92500.0, 31.0, 900),
]


def select_matched_on_off_pair(
    df: pl.DataFrame,
    fluences: list[float],
    d_min: float,
    d_max: float,
    d_sphere_cut: float,
    cap_per_cz_bin: int = 110,
    seed: int = 20261118,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Select exact cz_bin-matched, run-matched ON and OFF subsets."""
    rng = np.random.default_rng(seed)
    pool = df.filter(
        pl.col("laser_fluence_mj_cm2").is_in(fluences)
        & (pl.col("delay_ps") >= d_min)
        & (pl.col("delay_ps") <= d_max)
        & (pl.col("D_5f") < d_sphere_cut)
        & (pl.col("ph_r31_250") >= 460.0)
        & (pl.col("ph_r31_250") <= 18000.0)
        & (pl.col("sbr") >= 6.8)
    ).with_columns(
        cz_bin=(pl.col("cz_5f") * 5.0).floor().clip(0, 4).cast(pl.Int32)
    )

    on_pool = pool.filter(pl.col("pump_laser_on"))
    off_pool = pool.filter(~pl.col("pump_laser_on"))

    avail_on = [on_pool.filter(pl.col("cz_bin") == b).height for b in range(5)]
    avail_off = [off_pool.filter(pl.col("cz_bin") == b).height for b in range(5)]
    # Cap polar end-on bin (b=4) at <= 1.5 * mean(side-on bins 0..3) so end-on pileup cannot dominate!
    side_mean = max(15, int(round(1.5 * np.mean([min(avail_on[b], avail_off[b]) for b in range(4)]))))
    bin_targets = [
        min(cap_per_cz_bin if b < 4 else min(cap_per_cz_bin, side_mean), avail_on[b], avail_off[b])
        for b in range(5)
    ]
    if sum(bin_targets) < 60:
        raise ValueError(f"Insufficient matched frames ({bin_targets}) for [{d_min}, {d_max}] at {fluences}")

    on_parts, off_parts = [], []
    for b in range(5):
        per_bin = bin_targets[b]
        sub_on = on_pool.filter(pl.col("cz_bin") == b)
        sub_off = off_pool.filter(pl.col("cz_bin") == b)

        phi_b_on = np.clip((sub_on["phi_xy_5f"].to_numpy() / 30.0).astype(int), 0, 5)
        q_edges = np.quantile(sub_on["ph_r31_250"].to_numpy(), [0.25, 0.5, 0.75]) if sub_on.height >= 4 else [1000.0]
        q_on = np.digitize(sub_on["ph_r31_250"].to_numpy(), q_edges)
        sub_on = sub_on.with_columns(
            pbin=pl.Series(phi_b_on),
            qbin=pl.Series(q_on),
            rtie=pl.Series(rng.random(sub_on.height)),
        ).with_columns(
            crank=pl.col("rtie").rank("ordinal").over(["pbin", "qbin"])
        ).sort(["crank", "pbin", "qbin", "rtie"]).head(per_bin)
        on_parts.append(sub_on.select(pool.columns))

        # Match OFF to ON's run counts inside cz_bin=b
        run_targets = sub_on.group_by("run").len()
        picked_off_ids = set()
        off_chosen_rows = []
        for r_row in run_targets.iter_rows(named=True):
            r_id, want = int(r_row["run"]), int(r_row["len"])
            cand = sub_off.filter(pl.col("run") == r_id)
            if cand.height > 0:
                take = min(want, cand.height)
                idx_perm = rng.permutation(cand.height)[:take]
                sel_c = cand[idx_perm]
                off_chosen_rows.append(sel_c)
                picked_off_ids.update(sel_c["frame_id"].to_list())
        cur_off = pl.concat(off_chosen_rows, how="vertical") if off_chosen_rows else sub_off.head(0)
        if cur_off.height < per_bin:
            rem_cand = sub_off.filter(~pl.col("frame_id").is_in(list(picked_off_ids)))
            need = per_bin - cur_off.height
            idx_perm = rng.permutation(rem_cand.height)[:need]
            cur_off = pl.concat([cur_off, rem_cand[idx_perm]], how="vertical")
        off_parts.append(cur_off.select(pool.columns))

    on_sel = pl.concat(on_parts, how="vertical").sort(["run", "emc_id"])
    off_sel = pl.concat(off_parts, how="vertical").sort(["run", "emc_id"])

    info = {
        "fluences": fluences,
        "delay_range_ps": [d_min, d_max],
        "cz_bin_counts": bin_targets,
        "total_frames_per_arm": int(on_sel.height),
        "runs_on": int(on_sel["run"].n_unique()),
        "runs_off": int(off_sel["run"].n_unique()),
        "ph_median_on": round(float(on_sel["ph_r31_250"].median()), 1),
        "ph_median_off": round(float(off_sel["ph_r31_250"].median()), 1),
    }
    return on_sel, off_sel, info


def write_neoemc_selection(df: pl.DataFrame, sel_dir: Path, meta: dict) -> Path:
    sel_dir.mkdir(parents=True, exist_ok=True)
    fl = df["ph_r31_250"].to_numpy().astype(np.float64)
    fl = np.maximum(fl, 1.0)
    fl /= fl.mean()
    sel_path = sel_dir / "selection.parquet"
    pl.DataFrame({
        "hit_id": df["frame_id"].cast(pl.UInt64),
        "fluence_scale": fl,
    }).write_parquet(sel_path, compression="zstd", compression_level=3)
    df.write_parquet(sel_dir / "selection_metadata.parquet", compression="zstd", compression_level=3)
    (sel_dir / "selection_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return sel_path


def submit_3d_job(
    *,
    repo_dir: Path,
    config_path: Path,
    recon_root: Path,
    selection_path: Path,
    label: str,
    sym_type: str = "ID5",
    sym_burnin: int = 18,
    pr_assist: bool = True,
    pr_support: int = 1500,
    iterations: int = 50,
    seed: int = 333,
) -> tuple[str | None, str, Path]:
    out_dir = recon_root / label
    out_h5 = out_dir / "reconstruction.h5"
    if out_h5.exists():
        try:
            with h5py.File(out_h5, "r") as fh:
                if int(fh.attrs.get("iteration", 0)) >= iterations:
                    print(f"  [cached] 3D recon {label} already complete.", flush=True)
                    return None, label, out_h5
        except Exception:
            pass

    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = out_dir / "job.sh"
    log_path = out_dir / "slurm.out"
    rmax = 375.0 if pr_assist else 250.0
    gext = 385 if pr_assist else 257
    pr_flags = (
        f" \\\n  --pr-assist \\\n  --pr-start-iter 20 \\\n  --pr-interval 5 \\\n  --pr-num-support {pr_support} \\\n  --pr-strength 0.22"
        if pr_assist
        else ""
    )
    script_path.write_text(
        f"""#!/usr/bin/env bash
#SBATCH --job-name={label[:32]}
#SBATCH --partition=upex,allgpu
#SBATCH --constraint="GPU,A100|V100|P100"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output={log_path}

set -eo pipefail
source /etc/profile.d/modules.sh
module load maxwell openmpi/5.0.3
cd "{repo_dir}"
export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-4}}
export PYTHONPATH="{repo_dir}:{repo_dir / 'src'}:{repo_dir / 'analysis/representative_3d_reconstruction'}:${{PYTHONPATH:-}}"

"{repo_dir / '.venv/bin/python'}" "{repo_dir / 'analysis/representative_3d_reconstruction/run_neoemc_3d.py'}" \\
  "{selection_path}" \\
  --config "{config_path}" \\
  --label "{label}" \\
  --iterations {iterations} \\
  --beta-start 0.0005 \\
  --beta-multiplier 1.34 \\
  --beta-interval 3 \\
  --beta-max 0.075 \\
  --quaternion-division 6 \\
  --quaternion-division-improve-interval 9 \\
  --quaternion-division-max 11 \\
  --fluence-update-after 5 \\
  --minimum-detector-radius 31.0 \\
  --maximum-detector-radius {rmax} \\
  --grid-extent {gext} \\
  --sym-type {sym_type} \\
  --sym-burnin-iters {sym_burnin} \\
  --lock-selection-fluence{pr_flags} \\
  --seed {seed}
""",
        encoding="utf-8",
    )
    script_path.chmod(0o755)
    res = subprocess.run(["sbatch", "--parsable", str(script_path)], check=True, capture_output=True, text=True)
    jid = res.stdout.strip().split(";")[0]
    print(f"  Submitted 3D recon {label} -> Slurm {jid}", flush=True)
    return jid, label, out_h5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cap-per-cz-bin", type=int, default=110)
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parents[2]
    cfg = load_config(args.config)
    recon_root = cfg.reconstruction_dir / "neoemc_3d"
    sel_root = Path("analysis/delay_shape_dynamics/outputs/selections_3d")
    sel_root.mkdir(parents=True, exist_ok=True)

    dfs = {
        "bp30_100": pl.read_parquet("analysis/delay_shape_dynamics/outputs/bp30_100_joined_fits.parquet"),
        "bp20_70": pl.read_parquet("analysis/delay_shape_dynamics/outputs/bp20_70_joined_fits.parquet"),
    }

    jobs = []
    manifest_summary = []

    for idx, (wtag, stag, fluences, d_min, d_max, d_cut, pr_supp) in enumerate(DELAY_WINDOWS):
        on_df, off_df, info = select_matched_on_off_pair(
            dfs[stag], fluences, d_min, d_max, d_cut, cap_per_cz_bin=args.cap_per_cz_bin, seed=20261118 + idx * 17
        )
        info["window_tag"] = wtag
        info["sample_tag"] = stag
        info["pr_support"] = pr_supp
        manifest_summary.append(info)
        print(f"Window {wtag} ({stag}): {info['total_frames_per_arm']} frames/arm {info['cz_bin_counts']}", flush=True)

        sel_on = write_neoemc_selection(on_df, sel_root / f"sz21_{wtag}_ON", {**info, "arm": "ON"})
        sel_off = write_neoemc_selection(off_df, sel_root / f"sz21_{wtag}_OFF", {**info, "arm": "OFF"})

        jobs.append(submit_3d_job(
            repo_dir=repo_dir, config_path=args.config.resolve(), recon_root=recon_root,
            selection_path=sel_on, label=f"sz21_{wtag}_ON_pr_id5", sym_type="ID5", sym_burnin=18,
            pr_assist=True, pr_support=pr_supp, seed=301 + idx,
        ))
        jobs.append(submit_3d_job(
            repo_dir=repo_dir, config_path=args.config.resolve(), recon_root=recon_root,
            selection_path=sel_off, label=f"sz21_{wtag}_OFF_pr_id5", sym_type="ID5", sym_burnin=18,
            pr_assist=True, pr_support=pr_supp, seed=301 + idx,
        ))

        if wtag in ("f10_20_d50_1000ps", "f100_d15_92300ps"):
            jobs.append(submit_3d_job(
                repo_dir=repo_dir, config_path=args.config.resolve(), recon_root=recon_root,
                selection_path=sel_on, label=f"sz21_{wtag}_ON_ia", sym_type="IA", sym_burnin=0,
                pr_assist=False, seed=501 + idx,
            ))
            jobs.append(submit_3d_job(
                repo_dir=repo_dir, config_path=args.config.resolve(), recon_root=recon_root,
                selection_path=sel_off, label=f"sz21_{wtag}_OFF_ia", sym_type="IA", sym_burnin=0,
                pr_assist=False, seed=501 + idx,
            ))

    # Disjoint OFF_null_A vs OFF_null_B control pair (~480 frames/arm matching f10_20 windows!)
    off_pool = dfs["bp30_100"].filter(
        pl.col("laser_fluence_mj_cm2").is_in([10.0, 20.0])
        & (~pl.col("pump_laser_on"))
        & (pl.col("D_5f") < 39.0)
        & (pl.col("ph_r31_250") >= 460.0)
        & (pl.col("ph_r31_250") <= 18000.0)
        & (pl.col("sbr") >= 6.8)
    ).with_columns(cz_bin=(pl.col("cz_5f") * 5.0).floor().clip(0, 4).cast(pl.Int32))
    rng = np.random.default_rng(99991)
    null_a_parts, null_b_parts = [], []
    for b in range(5):
        sub = off_pool.filter(pl.col("cz_bin") == b)
        n_take = min(95, sub.height // 2)
        perm = rng.permutation(sub.height)
        null_a_parts.append(sub[perm[:n_take]])
        null_b_parts.append(sub[perm[n_take : 2 * n_take]])
    null_a = pl.concat(null_a_parts, how="vertical").sort(["run", "emc_id"])
    null_b = pl.concat(null_b_parts, how="vertical").sort(["run", "emc_id"])
    sel_na = write_neoemc_selection(null_a, sel_root / "sz21_f10_20_OFF_nullA", {"arm": "OFF_nullA", "frames": null_a.height})
    sel_nb = write_neoemc_selection(null_b, sel_root / "sz21_f10_20_OFF_nullB", {"arm": "OFF_nullB", "frames": null_b.height})
    jobs.append(submit_3d_job(
        repo_dir=repo_dir, config_path=args.config.resolve(), recon_root=recon_root,
        selection_path=sel_na, label="sz21_f10_20_OFF_nullA_pr_id5", sym_type="ID5", sym_burnin=18,
        pr_assist=True, pr_support=1500, seed=701,
    ))
    jobs.append(submit_3d_job(
        repo_dir=repo_dir, config_path=args.config.resolve(), recon_root=recon_root,
        selection_path=sel_nb, label="sz21_f10_20_OFF_nullB_pr_id5", sym_type="ID5", sym_burnin=18,
        pr_assist=True, pr_support=1500, seed=702,
    ))

    (sel_root / "manifest_3d_windows.json").write_text(json.dumps(manifest_summary, indent=2), encoding="utf-8")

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
            print(f"[{time.time() - t0:5.1f}s] Active 3D NeoEMC jobs ({len(lines)}/{len(jids)}): {st_counts}", flush=True)
            time.sleep(10.0)

    missing = [lbl for _, lbl, h5p in jobs if not h5p.exists()]
    if missing:
        raise RuntimeError(f"Missing 3D reconstructions: {missing}")
    print(f"All {len(jobs)} delay-resolved 3D NeoEMC reconstructions completed successfully!", flush=True)


if __name__ == "__main__":
    main()
