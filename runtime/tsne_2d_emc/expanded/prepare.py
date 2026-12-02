"""Measure both reference annuli for every indexed hit and partition in run order."""

import json
import os
from pathlib import Path

import emcfile as ef
import numpy as np
import polars as pl

from xfel10572.emc_source import BEAM, GEOMETRY, RESULTS, SAMPLES

ROOT = Path(os.environ.get("XFEL_EXPANDED_ROOT", RESULTS / "expanded-r40-400"))
REF = (
    BEAM
    / "reconstruction/clcc_emc2d_cumulative/au_bipyramids_30_100_full_det_v3_bin4_r40_400_p8000_g5_array"
)


def prepare(name):
    if (ROOT / "jobs.jsonl").exists():
        raise FileExistsError("This selection already has submitted jobs")
    detector = ef.detector(GEOMETRY)
    radius = np.linalg.norm(detector.coor, axis=1)
    masks = [
        (detector.mask == 0) & (radius >= inner) & (radius <= 400) for inner in (40, 80)
    ]
    root = ROOT / name
    chunks = root / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    metadata = pl.read_parquet(RESULTS / name / "indexed.parquet").sort("run", "emc_id")
    parts = []
    for (run,), rows in metadata.group_by("run", maintain_order=True):
        photons = ef.file_patterns(BEAM / f"emc/bin4/r{run:04d}.emc")[:]
        assert np.array_equal(rows["emc_id"], np.arange(len(photons)))
        parts.append(
            rows.with_columns(
                pl.Series(f"photons_{inner}_400", photons[:, mask].sum(axis=1))
                for inner, mask in zip((40, 80), masks)
            )
        )
    rows = pl.concat(parts)
    counts = rows["photons_40_400"]
    stats = {
        "indexed": len(rows),
        "retained_40": counts.sum() / rows["photons_all_good"].sum(),
        "retained_80": rows["photons_80_400"].sum() / rows["photons_all_good"].sum(),
        "zero_40": int((counts == 0).sum()),
        "zero_80": int((rows["photons_80_400"] == 0).sum()),
    }
    assert rows["frame_id"].n_unique() == len(rows)
    rows.write_parquet(root / "indexed.parquet")
    rows = rows.filter(pl.col.photons_40_400 > 0)
    rows.write_parquet(root / "selection.parquet")
    for shard, ids in enumerate(np.array_split(rows["frame_id"].to_numpy(), 32)):
        path = f"chunk_{shard:03d}.parquet"
        if name == "bp30":
            assert np.array_equal(
                ids, pl.read_parquet(REF / "chunks" / path)["frame_id"]
            )
        pl.DataFrame({"frame_id": ids}).write_parquet(chunks / path)
    (root / "radial.json").write_text(json.dumps(stats, indent=2))
    print(name, stats, flush=True)


if __name__ == "__main__":
    for sample in SAMPLES:
        prepare(sample)
