"""Refit a fixed discovery-only orientation/brightness sample with wider size bounds."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from xfel10572.pr3d.inputs import InputRelease
from xfel10572.pr3d.selection.fitting import MODEL_KEYS, SOURCES, axes
from xfel10572.pr3d.selection.mcmc import fit_counts
from xfel10572.pr3d.selection.model import Likelihood
from xfel10572.pr3d.selection.pipeline import chunk_rows, products
from xfel10572.pr3d.selection.provenance import RECEIPT, binding, publish, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("stream", choices=("A", "B"))
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--recover-states", type=Path)
    args = parser.parse_args()
    root = args.output.resolve() / args.stream
    config = json.loads(Path("runtime/pr_assisted_3d/selection/config.json").read_text())
    paths = products(root, "fit", config["fit_chunks"])
    primary = pl.read_parquet([p / "fit.parquet" for p in paths])
    seed = config["seed"] + (args.stream == "B") * 104729 + 10101
    strata = (
        primary.with_columns(
            polar=(5*pl.col.axis_z).floor().clip(0, 4).cast(pl.Int8),
            brightness=pl.col.fit_support_photons.log(2).floor().cast(pl.Int8),
            hash=pl.col.frame_id.hash(seed=seed),
        ).sort("hash").with_columns(
            rank=pl.col.frame_id.cum_count().over("polar", "brightness"),
        ).filter(pl.col.rank <= 12)
    )
    release = InputRelease()
    source = release.open("discovery", args.stream, radius=(40, 240))
    rows = strata.join(source.frames.select("frame_id", "run", "emc_id"), on="frame_id",
                       validate="1:1").sort("run", "emc_id")
    rows = chunk_rows(rows, args.chunk, 8)
    model_config = {k: config[k] for k in MODEL_KEYS}
    model_config.update(length_nm=[52.0, 150.0], diameter_nm=[16.0, 49.0])
    model_seed = seed + 17 * args.chunk
    previous = root / f"bounds-{args.chunk:03d}"
    dest = previous
    stage, upstream = "bounds", paths
    if args.recover_states is not None:
        verify(previous)
        dest = args.recover_states / args.stream / previous.name
        stage, upstream = "bounds-recovery", [*paths, previous]
        old = json.loads((previous / RECEIPT).read_text())["binding"]["config"]
        if old["model"] != model_config or old["seed"] != model_seed:
            raise ValueError("Recovery must use the original third-fit configuration and seed")
    spec = binding(stage, release, dict(model=model_config, seed=model_seed, max_per_cell=12,
                                           chunks=8), args.stream, args.chunk,
                   [*SOURCES, Path(__file__)], upstream)
    with publish(dest, spec) as work:
        if work is None:
            return
        sparse, detector, ids = source.read(rows)
        if not np.array_equal(ids, rows["frame_id"]):
            raise ValueError("Bounds sensitivity changed frame order")
        detector_model = Likelihood(
            detector.coor, detector.factor, model_config, detector.ewald_rad
        )
        result = fit_counts(detector_model, sparse.tocsr().toarray(), model_seed)
        alt_axis = axes(result["quats"])
        reference_axis = rows.select("axis_x", "axis_y", "axis_z").to_numpy()
        angle = np.rad2deg(np.arccos(
            np.clip(np.abs(np.sum(alt_axis * reference_axis, axis=1)), 0, 1)
        ))
        paired = rows.select("frame_id", "polar", "brightness", "length_nm", "diameter_nm").with_columns(
            alternative_length_nm=pl.Series(result["params"][:, 0]),
            alternative_diameter_nm=pl.Series(result["params"][:, 1]),
            alternative_abs_axis_z=pl.Series(np.abs(alt_axis[:, 2])),
            axis_change_deg=pl.Series(angle),
            log_likelihood_change=pl.Series(
                result["best_score"] - rows["best_log_likelihood_no_exposure"].to_numpy()
            ),
        )
        paired.write_parquet(work / "paired.parquet")
        if args.recover_states is not None:
            original = pl.read_parquet(previous / "paired.parquet")
            if not paired.select("frame_id").equals(original.select("frame_id")):
                raise ValueError("Recovered third-fit frame identities differ")
            # GPU reductions can move annealed paths. Preserve the archived
            # summary as independent evidence even when a replay differs.
            np.savez_compressed(
                work / "states.npz", frame_id=ids, draws=result["samples"],
                best=np.column_stack((result["params"], result["quats"],
                                      result["tip"], result["best_score"])),
            )


if __name__ == "__main__":
    main()
