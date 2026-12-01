"""Measure detector-coordinate recurrence in the complete expanded bp30 cohort."""

import argparse
import hashlib
import json
from pathlib import Path

import emcfile as ef
import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from xfel10572.emc_source import BEAM, GEOMETRY, RESULTS, SAMPLES

ROOT = RESULTS / "expanded-r40-400/bp30"
EXPORT = Path("assets/results/tsne_2d_emc_viewer/bp30/iter0004/selection.parquet")
DEFAULT = Path("assets/results/bp30_cleanup_cni143/v1")


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metadata():
    cohort = pl.read_parquet(ROOT / "selection.parquet")
    assigned = pl.read_parquet(ROOT / "iter0004/max_loglikeli.parquet")
    rows = cohort.with_columns(pl.col.frame_id.alias("hit_id")).join(
        assigned, on="hit_id", validate="1:1"
    )
    keys = ["frame_id", "run", "emc_id"]
    db = pl.read_parquet(BEAM / "emc/db.parquet")
    assert rows.height == cohort.height == assigned.height
    assert rows["sample"].unique().to_list() == [SAMPLES["bp30"]]
    assert rows.select(pl.struct("run", "emc_id").n_unique()).item() == rows.height
    assert not rows.join(db, on=keys, how="anti").height
    assert np.array_equal(
        rows["hit_id"],
        (rows["train_id"].to_numpy() << 12) | rows["pulse_id"].to_numpy(),
    )
    exported = pl.read_parquet(EXPORT)
    assert exported["hit_id"].n_unique() == exported.height
    assert not exported.join(
        rows, on=["hit_id", "model_id", "emc_id", "run"], how="anti"
    ).height
    return rows.with_columns(
        pl.col.hit_id.is_in(exported["hit_id"].implode()).alias("example")
    ).sort("run", "emc_id")


def geometry():
    det = ef.detector(GEOMETRY)
    radius = np.linalg.norm(det.coor, axis=1)
    ids = np.flatnonzero((det.mask == 0) & (radius >= 40) & (radius <= 400))
    # Immediate good neighbors on the measured bin4 grid (pitch ~4 native units).
    xyz = det.coor[ids]
    dist, near = cKDTree(xyz).query(xyz, k=9)
    neighbors = np.where(dist[:, 1:] <= 6, near[:, 1:], len(ids))
    return det, ids, neighbors


def profile(out):
    if not out.resolve().is_relative_to(Path("assets/results").resolve()):
        raise ValueError("Choose a new directory under assets/results")
    out.mkdir(parents=True, exist_ok=False)
    inputs = {
        str(p.resolve()): fingerprint(p)
        for p in [
            GEOMETRY,
            BEAM / "emc/db.parquet",
            ROOT / "selection.parquet",
            ROOT / "iter0004/max_loglikeli.parquet",
            EXPORT,
        ]
    }
    rows = metadata()
    _, ids, neighbors = geometry()
    size = len(ids)
    runs, events, frame_stats = [], [], []
    for group in rows.partition_by("run", maintain_order=True):
        run = group["run"][0]
        path = BEAM / f"emc/bin4/r{run:04d}.emc"
        inputs[str(path)] = fingerprint(path)
        raw = ef.file_patterns(path)
        local = group["emc_id"].to_numpy()
        assert raw.shape == (len(local), 65536) and np.array_equal(
            local, np.arange(len(local))
        )
        total = np.zeros(size, dtype=np.int64)
        lit = np.zeros_like(total)
        isolated = np.zeros_like(total)
        weak_three = np.zeros_like(total)
        for start in range(0, len(local), 128):
            batch = group.slice(start, 128)
            dense = (
                raw[batch["emc_id"].to_numpy()][:, ids]
                .todense()
                .reshape(batch.height, size)
            )
            assert np.array_equal(dense.sum(axis=1), batch["photons_40_400"])
            weak = batch["photons_40_400"].to_numpy() <= 500
            weak_three += (dense[weak] >= 3).sum(axis=0)
            total += dense.sum(axis=0)
            lit += (dense > 0).sum(axis=0)
            f, p = np.nonzero(dense >= 8)
            # Sentinel for absent neighbors has zero photons.
            padded = np.pad(dense, ((0, 0), (0, 1)))
            peak = dense[f, p]
            nearby = padded[f[:, None], neighbors[p]].max(axis=1)
            take = (peak >= 4 * (1 + nearby)) & ((neighbors[p] < size).sum(axis=1) >= 3)
            f, p = f[take], p[take]
            if len(f):
                events.append(
                    pl.DataFrame(
                        {
                            "hit_id": batch["hit_id"].to_numpy()[f],
                            "pixel_id": ids[p],
                            "peak": peak[take],
                            "neighbor_max": nearby[take],
                        }
                    )
                )
            isolated += np.bincount(p, minlength=size)
            frame_stats.append(
                batch.select("hit_id").with_columns(
                    pl.Series("lit_pixels", np.count_nonzero(dense, axis=1)),
                    pl.Series("peak", dense.max(axis=1)),
                    pl.Series("isolated_peaks", np.bincount(f, minlength=batch.height)),
                )
            )
        runs.append(
            pl.DataFrame(
                {
                    "pixel_id": ids,
                    "photons": total,
                    "lit": lit,
                    "isolated": isolated,
                    "weak_three": weak_three,
                }
            ).with_columns(
                pl.lit(run).alias("run"),
                pl.lit(group.height).alias("frames"),
                pl.lit((group["photons_40_400"] <= 500).sum()).alias("weak_frames"),
            )
        )
    (out / "source_sha256.json").write_text(json.dumps(inputs, indent=2) + "\n")
    pl.concat(runs).write_parquet(out / "run_pixels.parquet")
    pl.concat(frame_stats).write_parquet(out / "frame_scores.parquet")
    pl.concat(events).write_parquet(out / "isolated_peaks.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    profile(parser.parse_args().out)
