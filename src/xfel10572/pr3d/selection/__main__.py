"""Recompute bp30 discovery features, 2D EMC, parametric fits and seed selections."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from xfel10572.pr3d.inputs import DEFAULT_RELEASE, InputRelease
from .provenance import HERE, binding, publish
from .quality import Quality

ROOT = HERE.parents[3]
CONFIG = ROOT / "runtime/pr_assisted_3d/selection/config.json"
STAGES = ("quality", "emc", "score", "candidates", "fit", "select", "audit")


def chunk_rows(frames, index, chunks):
    if not 0 <= index < chunks:
        raise ValueError(f"Chunk {index} outside 0..{chunks - 1}")
    start = len(frames) * index // chunks
    stop = len(frames) * (index + 1) // chunks
    return frames.slice(start, stop - start)


def quality(args, conf, release, root):
    source = release.open("discovery", args.stream, radius=(40, 600))
    frames = source.frames.sort("run", "emc_id")
    rows = chunk_rows(frames, args.chunk, conf["quality_chunks"])
    dest = root / f"quality-{args.chunk:03d}"
    expected = binding(
        "quality", release, {"chunks": conf["quality_chunks"]}, args.stream,
        args.chunk, [HERE / "quality.py"], [],
    )
    with publish(dest, expected) as work:
        if work is None:
            return
        geometry = Quality(source.detector)
        tables = []
        for batch in rows.iter_slices(512):
            counts, _, ids = source.read(batch)
            tables.append(geometry.compute(counts.tocsr(), ids))
        features = pl.concat(tables)
        if not np.array_equal(features["frame_id"], rows["frame_id"]):
            raise ValueError("Quality photon reads differ from the requested order")
        features.write_parquet(work / "features.parquet")
        print(f"Measured features for {len(features)} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("stream", choices=("A", "B"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    conf = json.loads(args.config.read_text())
    root = args.output.resolve() / args.stream
    root.mkdir(exist_ok=True)
    root.chmod(0o750)
    release = InputRelease(args.release)
    if args.stage == "quality":
        quality(args, conf, release, root)
    else:
        from . import pipeline
        getattr(pipeline, args.stage)(args, conf, release, root)


if __name__ == "__main__":
    main()
