"""Verify all expanded generations through the viewer and archive their outputs."""

import csv
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import h5py
import numpy as np
import polars as pl
from prepare import ROOT

from xfel10572.emc_source import SAMPLES

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from viewer import discover_generations, join_metadata, load_generation, load_metadata


def package(sample, delivery):
    root = ROOT / sample
    metadata = load_metadata(root)
    stages = discover_generations(root)
    assert [stage.name for stage in stages] == [f"iter{i:04d}" for i in range(5)]
    files = [root / "selection.parquet", root / "radial.json"]
    counts = []
    previous_scores = None
    for g, stage in enumerate(stages):
        registry = root / "model_registry" / f"{stage.name}.parquet"
        models, xy, hits = load_generation(root, g, include_images=False)
        joined = join_metadata(hits, metadata)
        assert len(joined) == len(metadata)
        assert np.isfinite(xy).all()
        scores = hits["loglikeli"].to_numpy()
        assert np.isfinite(scores).all()
        if previous_scores is not None:
            assert (scores >= previous_scores).all()
        previous_scores = scores
        assert (hits["models_evaluated"] == len(models)).all()
        with h5py.File(stage / "loglikeli/cl.h5") as h:
            rows = np.searchsorted(models["model_id"], hits["model_id"])
            assert np.array_equal(h["pattern_tsne"][:], xy[rows])
        audit = pl.read_parquet(stage / "quality/*.parquet").sort("model_id")
        images = pl.read_parquet(registry).sort("model_id")
        assert audit.filter(pl.col.accepted)["model_id"].equals(images["model_id"])
        values = images["model"].to_numpy()
        assert values.shape == (len(images), 163, 163) and np.isfinite(values).all()
        assert (values >= 0).all()
        stats = json.loads((stage / "summary.json").read_text())
        occupancy = pl.read_csv(stage / "occupancy.csv").sort("model_id")
        assert np.array_equal(occupancy["model_id"], models["model_id"])
        assert np.array_equal(
            occupancy["len"], np.bincount(rows, minlength=len(models))
        )
        assert stats["attempted"] == 256 + g * 512
        assert stats["registered"] == len(models)
        assert stats["occupied"] == hits["model_id"].n_unique()
        assert stats["hits"] == len(hits)
        counts.append(
            dict(
                sample=sample,
                generation=g,
                new_attempted=len(audit),
                new_accepted=len(images),
                **{
                    k: stats[k] for k in ("attempted", "registered", "occupied", "hits")
                },
            )
        )
        audit.write_parquet(stage / "quality.parquet")
        files.extend(
            [
                registry,
                stage / "quality.parquet",
                stage / "occupancy.csv",
                stage / "summary.json",
                stage / "max_loglikeli.parquet",
                stage / "loglikeli/cl.h5",
            ]
        )
    files.extend(
        [stages[-1] / "condition_counts.parquet", stages[-1] / "model_summary.csv"]
    )
    archive = delivery / f"{sample}-five-generations.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=1) as z:
        for path in files:
            z.write(path, path.relative_to(ROOT))
    with ZipFile(archive) as z:
        assert z.testzip() is None
    print(sample, archive.stat().st_size, flush=True)
    return counts


if __name__ == "__main__":
    delivery = ROOT / "delivery"
    delivery.mkdir(exist_ok=True)
    counts = [row for sample in SAMPLES for row in package(sample, delivery)]
    with (delivery / "generation-counts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=counts[0].keys())
        writer.writeheader()
        writer.writerows(counts)
