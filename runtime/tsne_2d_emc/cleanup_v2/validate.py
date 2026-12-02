"""Audit each delivered generation through the viewer and seal the scientific outputs."""

import hashlib
import json
import sys
from pathlib import Path

import emcfile as ef
import numpy as np
import polars as pl
from prepare import ROOT

from xfel10572.emc_source import PatternSource, SAMPLES
from xfel10572.emc_viewer import read_frame

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_viewer import check_edge_cases, check_generation
from viewer import load_generation


def validate_sample(root):
    metadata = pl.read_parquet(root / "selection.parquet")
    source = PatternSource(root / "selection.parquet")
    probe = metadata.sample(3, seed=333)
    photons, _, _ = source.read(probe.select("frame_id"))
    detector = ef.detector(root / "detector.h5")
    renderer = ef.detector_renderer(detector[source.pixels])
    for i, record in enumerate(probe.iter_rows(named=True)):
        np.testing.assert_array_equal(
            read_frame(record, root), renderer.render(photons[i])
        )
    previous = None
    registered = 0
    for g in range(5):
        stage = root / f"iter{g:04d}"
        summary = json.loads((stage / "summary.json").read_text())
        audit = pl.read_parquet(stage / "quality/*.parquet").sort("model_id")
        accepted = audit.filter(pl.col.accepted)["model_id"]
        registry = pl.read_parquet(
            root / "model_registry" / f"iter{g:04d}.parquet"
        ).sort("model_id")
        assert accepted.equals(registry["model_id"])
        assert len(audit) == (512 if g else 256)
        assert np.isfinite(registry["model"].to_numpy()).all()
        registered += len(registry)
        assert registered == summary["registered"]
        assert summary["hits"] == len(metadata)
        _, _, rows = load_generation(root, g, include_images=False)
        assert (rows["models_evaluated"] == registered).all()
        assert rows["loglikeli"].is_finite().all()
        if previous is not None:
            assert (rows["loglikeli"] >= previous).all()
        previous = rows["loglikeli"]
        subset = check_generation(
            root, g, len(metadata), summary["occupied"], registered
        )
        occupancy = pl.read_csv(stage / "occupancy.csv").sort("model_id")
        counts = rows.group_by("model_id").len()
        assert (
            occupancy.join(counts, on="model_id", how="left", suffix="_actual")
            .filter(pl.col.len != pl.col.len_actual.fill_null(0))
            .is_empty()
        )
        audit.write_parquet(stage / "quality.parquet")
    check_edge_cases(subset.head(10))


def main():
    for name in SAMPLES:
        validate_sample(ROOT / name)
    # Include shard membership, native models, exact scorer outputs and delivered tables.
    paths = [
        p
        for p in ROOT.rglob("*")
        if p.is_file()
        and p.suffix
        in {".json", ".jsonl", ".csv", ".parquet", ".h5", ".png", ".pdf", ".lock"}
        and "code" not in p.relative_to(ROOT).parts
        and p.name != "submission.lock"
    ]
    with (ROOT / "artifacts.sha256").open("w") as out:
        for path in sorted(paths):
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            print(digest, path.relative_to(ROOT), sep="  ", file=out)


if __name__ == "__main__":
    main()
