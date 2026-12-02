"""Stages for independent bp30 discovery streams."""

import json
from pathlib import Path

import emcfile as ef
import numpy as np
import polars as pl

from .provenance import HERE, binding, publish, verify


def chunk_rows(frames, index, chunks):
    if not 0 <= index < chunks:
        raise ValueError(f"Chunk {index} outside 0..{chunks - 1}")
    start = len(frames) * index // chunks
    stop = len(frames) * (index + 1) // chunks
    return frames.slice(start, stop - start)


def products(root, stage, chunks):
    paths = [root / f"{stage}-{i:03d}" for i in range(chunks)]
    for path in paths:
        verify(path)
    return paths


def inputs_with_features(root, release, stream, chunks):
    paths = products(root, "quality", chunks)
    frames = release.frames("discovery", stream).sort("run", "emc_id")
    features = pl.read_parquet([p / "features.parquet" for p in paths])
    if not np.array_equal(features["frame_id"], frames["frame_id"]):
        raise ValueError("Quality shards do not cover the ordered discovery scope")
    return frames.hstack(features.drop("frame_id")), paths


def quality_gate(frames):
    count = pl.col.photons_r40_220
    lower = max(300, frames.select(count.quantile(0.72)).item())
    upper = min(18000, frames.select(count.quantile(0.975)).item())
    sbr = pl.col.signal_background_ratio
    diff = pl.col.estimated_diffuse_fraction
    pair = pl.col.friedel_pair_photons
    asym = pl.col.friedel_asymmetry
    return frames.with_columns(
        good_photons=count.is_between(lower, upper),
        good_background=((sbr >= 2.5) & (diff <= 0.39)).fill_null(False),
        good_friedel=(
            (pair >= 60) & (asym <= 0.36 + 2.2 / pair.sqrt())
        ).fill_null(False),
        historical_photons=count.is_between(580, 18000),
    ).with_columns(
        eligible_quality=pl.all_horizontal("good_photons", "good_background", "good_friedel")
    ), {"photon_lower": lower, "photon_upper": upper,
        "signal_background_min": 2.5, "diffuse_fraction_max": 0.39,
        "friedel_pair_min": 60, "friedel_asymmetry_limit": "0.36 + 2.2 / sqrt(pair photons)"}


def projected(detector):
    det = ef.project_detector_to_2d(detector, pixel_space="real")
    if not np.array_equal(detector.factor, det.factor):
        raise ValueError("2D projection changed the measured exposure scale")
    return det


def emc(args, conf, release, root):
    from emcclassify.emc2d import ReconstructionConfig, reconstruct

    frames, paths = inputs_with_features(root, release, args.stream, conf["quality_chunks"])
    quality, _ = quality_gate(frames)
    training = quality.filter("eligible_quality").select("frame_id")
    n_shards = conf["emc_shards"]
    samples = conf["emc_training_per_shard"]
    num_models = conf["emc_models_per_shard"]
    iterations = conf["emc_iterations"]
    seed = conf["seed"] + (args.stream == "B") * 104729
    if args.pilot:
        training = training.sample(n=192, seed=seed, shuffle=True)
        n_shards, samples, num_models, iterations = 1, 192, 3, 5
    else:
        samples = min(samples, len(training) // n_shards)
        training = training.sample(n=samples * n_shards, seed=seed, shuffle=True)
    training = chunk_rows(training, args.chunk, n_shards)
    dest = root / (f"emc-pilot-{args.chunk:03d}" if args.pilot else f"emc-{args.chunk:03d}")
    expected = binding(
        "emc", release, dict(seed=seed, pilot=args.pilot, samples=samples,
                             shards=n_shards, models=num_models, iterations=iterations),
        args.stream, args.chunk, [Path(__file__)], paths,
    )
    with publish(dest, expected) as work:
        if work is None:
            return
        training.write_parquet(work / "training.parquet")
        source = release.open("discovery", args.stream)
        patterns, detector, _ = source.read(training)
        detector = projected(detector)
        model_ids = list(range(args.chunk * num_models, (args.chunk + 1) * num_models))
        config = ReconstructionConfig(
            str(work / "native.parquet"), model_ids, iterations, 0, seed + args.chunk * 23
        )
        reconstruct(patterns, detector, config)
        native = pl.read_parquet(config.output_fn)
        images = native["model"].to_numpy(writable=True)
        axis = np.arange(detector.den_size) - detector.den_size // 2
        radius = np.hypot(axis[:, None], axis)
        radii = np.linalg.norm(detector.coor, axis=1)
        # Exclude the bilinear interpolation boundary of the projected annulus.
        annulus = (radius >= radii.min() + 1) & (radius <= radii.max() - 1)
        bad = (~np.isfinite(images[:, annulus])).sum(axis=1)
        keep = (bad == 0) & (np.nanmax(images[:, annulus], axis=1) > 0) & (
            ~np.any(np.isinf(images) | (images < 0), axis=(1, 2))
        )
        if not np.array_equal(native["model_id"], model_ids) or keep.sum() < 2:
            raise ValueError(f"EMC model identity or annular support failed: {bad}")
        native.select("model_id").with_columns(
            pl.Series("invalid_annular_sites", bad), pl.Series("accepted", keep)
        ).write_parquet(work / "model_quality.parquet")
        images[np.isnan(images)] = 0
        native.with_columns(pl.Series("model", images)).filter(keep).write_parquet(
            work / "models.parquet"
        )


def score(args, conf, release, root):
    from emcclassify.emc2d import score as score_models

    paths = products(root, "emc-pilot" if args.pilot else "emc",
                     1 if args.pilot else conf["emc_shards"])
    source = release.open("discovery", args.stream)
    n = 1 if args.pilot else conf["score_chunks"]
    frames = source.frames.sort("run", "emc_id")
    frames = frames.sample(n=256, seed=conf["seed"]).sort("run", "emc_id") if args.pilot else frames
    rows = chunk_rows(frames, args.chunk, n)
    output = root / (f"score-pilot-{args.chunk:03d}" if args.pilot else f"score-{args.chunk:03d}")
    expected = binding("score", release, dict(pilot=args.pilot, chunks=n, seed=conf["seed"]),
                       args.stream, args.chunk, [Path(__file__)], paths)
    with publish(output, expected) as work:
        if work is None:
            return
        models = pl.read_parquet([p / "models.parquet" for p in paths]).sort("model_id")
        if models["model_id"].n_unique() != len(models):
            raise ValueError("Repeated 2D model identity")
        patterns, detector, ids = source.read(rows)
        path = work / "scores.parquet"
        score_models(patterns, projected(detector), ids,
                     zip(models["model_id"], models["model"].to_numpy()), path, top_k=2)
        scores = pl.read_parquet(path)
        if not np.array_equal(scores["hit_id"].unique().sort(), np.sort(ids)):
            raise ValueError("Scored IDs differ from discovery slice")
        if scores.filter(~pl.col.loglikeli.is_finite()).height or scores.height != 2 * len(ids):
            raise ValueError("2D EMC did not return two finite likelihoods per frame")


def candidates(args, conf, release, root):
    from emcclassify import clcc

    pilot = args.pilot
    frames, qualities = inputs_with_features(root, release, args.stream, conf["quality_chunks"])
    models = products(root, "emc-pilot" if pilot else "emc",
                      1 if pilot else conf["emc_shards"])
    scores = products(root, "score-pilot" if pilot else "score",
                      1 if pilot else conf["score_chunks"])
    seed = conf["seed"] + (args.stream == "B") * 104729
    expected = binding(
        "candidates", release, dict(seed=seed, budget=conf["fit_frames_per_stream"], pilot=pilot),
        args.stream, 0, [Path(__file__)], qualities + models + scores,
    )
    with publish(root / ("candidates-pilot" if pilot else "candidates"), expected) as work:
        if work is None:
            return
        likelihoods = work / "iter0000" / "loglikeli"
        likelihoods.mkdir(parents=True)
        registry = work / "model_registry"
        registry.mkdir()
        averages = pl.read_parquet([p / "models.parquet" for p in models]).sort("model_id")
        averages.write_parquet(registry / "iter0000.parquet")
        for path in scores:
            pl.read_parquet(path / "scores.parquet").write_parquet(likelihoods / f"{path.name}.parquet")

        # Common-line comparisons use an interior interval in 2D binned pixels.
        clcc.main(likelihoods, radius=(13, 63), r_samples=48, theta_samples=72,
                  coverage=1, cuda=False, random_state=seed)
        embedded = ef.read_obj_h5(likelihoods / "cl.h5")
        if not np.isfinite(embedded["tsne"]).all():
            raise ValueError("Nonfinite 2D class embedding")
        assignments = pl.read_parquet(work / "iter0000/max_loglikeli.parquet")
        if assignments["model_id"].n_unique() < 2:
            raise ValueError("2D assignment collapsed to one class")
        assignments = assignments.rename({"hit_id": "frame_id"})
        quality, thresholds = quality_gate(frames)
        full = quality.join(assignments, on="frame_id", how="left", validate="1:1",
                            maintain_order="left")
        if not pilot and full["model_id"].null_count():
            raise ValueError("Missing discovery assignments")
        eligible = full.filter(pl.col.eligible_quality & pl.col.model_id.is_not_null())
        # Preserve class/brightness strata when a compute budget binds.
        ranked = eligible.with_columns(
            photon_band=(pl.col.photons_r40_220.log(2).floor().cast(pl.Int16)),
            lottery=pl.col.frame_id.hash(seed=seed),
        ).sort("lottery").with_columns(
            priority=pl.col.frame_id.cum_count().over("model_id", "photon_band")
        ).sort("priority", "lottery")
        limit = 24 if pilot else conf["fit_frames_per_stream"]
        selected = ranked.head(limit).select("frame_id", "run", "emc_id", "model_id",
                                             "photon_band", "priority", "lottery")
        selected.sort("run", "emc_id").write_parquet(work / "fit_candidates.parquet")
        full.join(
            selected.select("frame_id", pl.lit(True).alias("scheduled_fit")),
            on="frame_id", how="left", validate="1:1", maintain_order="left",
        ).with_columns(pl.col.scheduled_fit.fill_null(False)).write_parquet(
            work / "discovery_features.parquet"
        )
        (work / "quality_gate.json").write_text(json.dumps({
            **thresholds, "discovery": len(full), "classified": len(assignments),
            "quality_eligible": len(eligible), "fit_candidates": len(selected),
            "occupied_2d_classes": assignments["model_id"].n_unique(),
        }, indent=2) + "\n")


def fit(args, conf, release, root):
    from .fitting import run_fit
    run_fit(args, conf, release, root, chunk_rows)


def select(args, conf, release, root):
    from .selection import run_selection
    run_selection(args, conf, release, root, products)


def audit(args, conf, release, root):
    from .selection import run_audit
    run_audit(args, conf, release, root)
