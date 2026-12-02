"""Fit sample-specific models, score the full selection and verify each generation."""

import argparse
import os

import emcfile as ef
import numpy as np
import polars as pl
from emcclassify import clcc, workflow
from emcclassify.emc2d import ReconstructionConfig, reconstruct, score

from xfel10572.emc_source import BEAM, RESULTS, SAMPLES, PatternSource

SEED = 333
CLCC = {"radius": (8, 65), "r_samples": 56, "theta_samples": 100, "random_state": SEED}


def register_shard(patterns, detector, config, output):
    # NeoEMC encodes zero-weight pixels as NaN. Preserve its native output.
    reconstruct(patterns, detector, config)
    shard = pl.read_parquet(config.output_fn)
    images = shard["model"].to_numpy(writable=True)
    axis = np.arange(detector.den_size) - detector.den_size // 2
    radius = np.hypot(axis[:, None], axis)
    measured = np.linalg.norm(detector.coor, axis=1)
    annulus = (radius >= measured.min()) & (radius <= measured.max())
    assert np.array_equal(shard["model_id"], config.models)
    if (
        np.isinf(images).any()
        or np.isnan(images[:, annulus]).any()
        or (images < 0).any()
    ):
        raise ValueError("Invalid intensity on the measured annulus")
    images[np.isnan(images)] = 0
    if not workflow.accepted_models(images).all():
        raise ValueError("Incomplete finite reconstruction")
    shard.with_columns(pl.Series("model", images)).write_parquet(output)


def validate(root, gen, metadata, side, expected):
    stage = root / f"iter{gen:04d}"
    models = pl.read_parquet(sorted((root / "model_registry").glob("*.parquet"))).sort(
        "model_id"
    )
    images = models["model"].to_numpy()
    ids = models["model_id"].to_numpy()
    assert np.array_equal(ids, np.arange(expected))
    assert np.array_equal(ids, models["source_model_id"])
    assert (
        images.shape == (expected, side, side)
        and workflow.accepted_models(images).all()
    )
    data = ef.read_obj_h5(stage / "loglikeli/cl.h5")
    assigned = pl.read_parquet(stage / "max_loglikeli.parquet").sort("hit_id")
    assert np.array_equal(assigned["hit_id"], metadata["frame_id"].sort())
    assert np.array_equal(data["hit_id"], assigned["hit_id"])
    assert (
        assigned["loglikeli"].is_finite().all() and assigned["model_id"].n_unique() > 1
    )
    assert np.isfinite(data["clcc"]).all() and np.ptp(data["clcc"], axis=0).max() > 0
    assert np.isfinite(data["tsne"]).all() and np.ptp(data["tsne"], axis=0).min() > 0
    assert np.array_equal(
        data["pattern_tsne"], data["tsne"][np.searchsorted(ids, assigned["model_id"])]
    )
    print(
        "verified generation",
        gen,
        "models",
        expected,
        "frames",
        assigned.height,
        flush=True,
    )


def control(metadata):
    # Balance on/off within a single run to fix preparation, fluence and delay.
    states = metadata.drop_nulls("pump_laser_on")
    counts = states.group_by("run", "pump_laser_on").len()
    run = (
        counts.group_by("run")
        .agg(pl.len().alias("states"), pl.col.len.min().alias("minimum"))
        .filter(pl.col.states == 2)
        .sort(["minimum", "run"], descending=[True, False])["run"][0]
    )
    rows = states.filter(pl.col.run == run)
    return pl.concat(
        [
            rows.filter(pl.col.pump_laser_on == state).sample(n=512, seed=SEED)
            for state in [False, True]
        ]
    ).sort("frame_id")


def main(name):
    pilot = name == "control"
    cohort = RESULTS / ("bp30" if pilot else name)
    metadata = pl.read_parquet(cohort / "selection.parquet")
    if pilot:
        metadata = control(metadata)
    root = RESULTS / name / f"job-{os.environ['SLURM_JOB_ID']}"
    root.mkdir(parents=True, exist_ok=False)
    metadata.write_parquet(root / "selection.parquet")
    source = PatternSource(root / "selection.parquet")
    probe = metadata.sample(n=9, seed=SEED)
    photons, det, ids = source.read(probe.select("frame_id"))
    assert np.array_equal(ids, probe["frame_id"])
    for row, (run, local) in enumerate(probe.select("run", "emc_id").iter_rows()):
        direct = ef.file_patterns(BEAM / f"emc/bin4/r{run:04d}.emc")[local]
        assert np.array_equal(direct[source.pixels], photons[row])
    # Randomized disjoint initial training shards decouple run order from models.
    shards, size, models = (2, 512, 3) if pilot else (4, 2048, 4)
    iters = 12 if pilot else 50
    training = metadata.select("frame_id").sample(
        n=shards * size, shuffle=True, seed=SEED
    )
    paths = []
    for i, batch in enumerate(training.iter_slices(size)):
        path = root / f"training-{i}.parquet"
        batch.sort("frame_id").write_parquet(path)
        paths.append(path)
    start = 0
    for gen in range(2):
        stage = root / f"iter{gen:04d}"
        if gen:
            paths = sorted(
                workflow.next(
                    root,
                    gen,
                    datasets=1 if pilot else 2,
                    patterns_per_dataset=size,
                    sigma=0.5,
                    seed=SEED + 1009,
                    id_column="frame_id",
                ).glob("*.parquet")
            )
            models = 2 if pilot else 3
        (stage / "models").mkdir(parents=True, exist_ok=True)
        for i, path in enumerate(paths):
            model_ids = list(range(start, start + models))
            output = stage / "models" / f"{start:05d}.parquet"
            patterns, detector, _ = source(path)
            native = stage / "native" / output.name
            native.parent.mkdir(exist_ok=True)
            config = ReconstructionConfig(
                str(native), model_ids, iters, 0, SEED + gen * 1009 + i * 23
            )
            register_shard(patterns, detector, config, output)
            start += models
        new_models = pl.read_parquet(workflow.validate(root, gen)).sort("model_id")
        for i, batch in enumerate(metadata.select("frame_id").iter_slices(4096)):
            patterns, detector, hit_ids = source.read(batch)
            score(
                patterns,
                detector,
                hit_ids,
                zip(new_models["model_id"], new_models["model"].to_numpy()),
                stage / "loglikeli" / f"score-{i:04d}.parquet",
            )
        clcc.main(stage / "loglikeli", **CLCC)
        validate(root, gen, metadata, det.den_size, start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=["control", *SAMPLES])
    main(parser.parse_args().sample)
