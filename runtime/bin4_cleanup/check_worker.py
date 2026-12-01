"""Exercise the production worker on every released selection/detector pair (GPU)."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import emcfile as ef
import numpy as np
import polars as pl
from common import LABELS, OUT, geometry, source
from emcclassify.emc2d import score

from xfel10572.emc_source import PatternSource


def check_worker(shard, shards, sample_union=False):
    det, radius, _ = geometry()
    annulus = (det.mask == 0) & (radius >= 40) & (radius <= 400)
    manifest = json.loads((OUT / "detectors/detectors.json").read_text())
    if sample_union and set(manifest) != set(LABELS):
        raise ValueError("Expected one static detector per sample")
    output = OUT / "validation"
    output.mkdir(exist_ok=True)
    records = []
    # Smooth positive reference in the same 2-D model coordinates as the G4 registry.
    # This checks the production likelihood for every sample including calibration runs.
    x = np.arange(-104, 105)
    xx, yy = np.meshgrid(x, x)
    model = np.ascontiguousarray(
        0.1 + np.exp(-(xx**2 + 1.5 * yy**2) / 1200), dtype=np.float64
    )
    with TemporaryDirectory(dir=output) as tmp:
        result = Path(tmp) / "scores.parquet"
        for scope in sorted(manifest)[shard::shards]:
            path = OUT / "datasets" / scope / "selection.parquet"
            rows = pl.read_parquet(
                path,
                columns=[
                    "frame_id",
                    "run",
                    "emc_id",
                    "clean_photons_40_400",
                    "pump_laser_on",
                    "pulse_id",
                ],
            )
            assert rows.height
            extra = []
            if sample_union:
                # A mixed-pulse call exercises the static detector through its normal API.
                extra = [
                    rows.group_by(c).first().select(rows.columns)
                    for c in ("run", "pulse_id")
                ]
            probe = (
                pl.concat(
                    [
                        rows.group_by("pump_laser_on").first().select(rows.columns),
                        rows.top_k(1, by="clean_photons_40_400"),
                        rows.sample(n=min(3, rows.height), seed=146),
                        *extra,
                    ]
                )
                .unique("frame_id")
                .sort("frame_id")
            )
            src = PatternSource(path)
            photons, detector, ids = src.read(probe.select("frame_id"))
            keep = annulus.copy()
            keep[manifest[scope]["bin4_added"]] = False
            np.testing.assert_array_equal(src.pixels, keep)
            np.testing.assert_array_equal(ids, probe["frame_id"])
            assert ef.detectors_allclose(
                detector, ef.project_detector_to_2d(det[keep], pixel_space="real")
            )
            dense = photons.todense().reshape(len(ids), -1)
            for i, (run, local) in enumerate(probe.select("run", "emc_id").iter_rows()):
                np.testing.assert_array_equal(
                    dense[i], ef.file_patterns(source(run))[local][keep]
                )
                if sample_union:
                    native_path = source(run).parent.parent / source(run).name
                    native = ef.file_patterns(native_path)[local].reshape(
                        16, 128, 4, 32, 4
                    )
                    np.testing.assert_array_equal(
                        native.sum(axis=(2, 4)).ravel()[keep], dense[i]
                    )
            np.testing.assert_array_equal(
                dense.sum(axis=1), probe["clean_photons_40_400"]
            )
            score(photons, detector, ids, [(0, model)], result)
            check = pl.read_parquet(result).sort("hit_id")
            np.testing.assert_array_equal(check["hit_id"], ids)
            assert check["loglikeli"].is_finite().all()
            records.append(
                probe.with_columns(
                    pl.lit(scope).alias("scope"),
                    check["loglikeli"],
                    pl.lit(int(keep.sum())).alias("pixels"),
                )
            )
    pl.concat(records).write_parquet(output / f"worker{shard:02d}.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--sample-union", action="store_true")
    args = parser.parse_args()
    check_worker(args.shard, args.shards, args.sample_union)
