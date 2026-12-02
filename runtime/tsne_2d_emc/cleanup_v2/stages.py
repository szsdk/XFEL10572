"""One independently retryable stage of the reference-scale EMCClassify graph."""

import argparse
import json

import emcfile as ef
import numpy as np
import polars as pl
from emcclassify import clcc, workflow
from emcclassify.emc2d import ReconstructionConfig, reconstruct, score
from prepare import RELEASE, verify
from study import ROOT, STUDY

from xfel10572.emc_source import BEAM, PatternSource

BATCH = 2048


def source_for(root):
    return PatternSource(root / "selection.parquet", radius=400, minimum_radius=40)


def bounds(gen):
    start = 0 if gen == 0 else 256 + (gen - 1) * 512
    return start, 32 if gen == 0 else 128, 8 if gen == 0 else 4


def fit(root, gen, shard):
    start, nshards, size = bounds(gen)
    assert 0 <= shard < nshards
    stage = root / f"iter{gen:04d}"
    for folder in ("native", "models", "quality"):
        (stage / folder).mkdir(parents=True, exist_ok=True)
    name = f"{shard:04d}.parquet"
    training = (
        stage / "patterns" / name
        if gen
        else root / "chunks" / f"chunk_{shard:03d}.parquet"
    )
    source = source_for(root)
    photons, detector, ids = source(training)
    if gen:
        assert len(ids) == 8000
    models = list(range(start + size * shard, start + size * (shard + 1)))
    config = ReconstructionConfig(
        str(stage / "native" / name), models, 80, 0, 333 + gen * 1009 + shard * 23
    )
    reconstruct(photons, detector, config)
    native = pl.read_parquet(config.output_fn)
    assert np.array_equal(native["model_id"], models)
    images = native["model"].to_numpy(writable=True)
    side = detector.den_size
    assert images.shape == (size, side, side)
    grid = np.arange(side) - side // 2
    distance = np.hypot(grid[:, None], grid)
    r = np.linalg.norm(detector.coor, axis=1)
    annulus = (distance >= r.min()) & (distance <= r.max())
    invalid = (~np.isfinite(images[:, annulus])).sum(axis=1)
    negative = (images < 0).sum(axis=(1, 2))
    infinite = np.isinf(images).sum(axis=(1, 2))
    unsupported = np.isnan(images).sum(axis=(1, 2)) - invalid
    images[np.isnan(images)] = 0
    complete = workflow.accepted_models(images)
    accepted = complete & (invalid == 0) & (negative == 0) & (infinite == 0)
    quality = native.select("model_id").with_columns(
        pl.Series("invalid_annulus", invalid),
        pl.Series("negative", negative),
        pl.Series("infinite", infinite),
        pl.Series("unsupported_nan", unsupported),
        pl.Series("disk_complete", complete),
        pl.Series("accepted", accepted),
    )
    native.with_columns(pl.Series("model", images)).filter(accepted).write_parquet(
        stage / "models" / name
    )
    quality.write_parquet(stage / "quality" / name)
    print(f"Shard {shard}: {accepted.sum()}/{size} accepted", flush=True)


def register(root, gen, pilot=False):
    stage = root / f"iter{gen:04d}"
    start, shards, size = bounds(gen)
    attempted = size if pilot else shards * size
    audit = pl.read_parquet(stage / "quality/*.parquet").sort("model_id")
    assert np.array_equal(audit["model_id"], np.arange(start, start + attempted))
    keep = audit.filter(pl.col.accepted)["model_id"]
    if keep.is_empty():
        raise ValueError("No complete models survived this generation")
    if len(keep) == attempted:
        workflow.validate(root, gen)
    else:
        # The locked validator requires contiguous IDs. Preserve the reference
        # gaps after applying its completeness predicate and the annulus checks.
        models = pl.read_parquet(stage / "models/*.parquet").sort("model_id")
        assert np.array_equal(models["model_id"], keep)
        assert workflow.accepted_models(models["model"].to_numpy()).all()
        dest = root / "model_registry"
        dest.mkdir(exist_ok=True)
        models.with_columns(
            pl.col.model_id.alias("source_model_id"),
            pl.lit(gen, dtype=pl.UInt32).alias("generation"),
        ).write_parquet(dest / f"iter{gen:04d}.parquet")
        (stage / "loglikeli").mkdir(exist_ok=True)


def score_rows(root, gen, index, stride):
    stage = root / f"iter{gen:04d}"
    metadata = pl.read_parquet(root / "selection.parquet", columns=["frame_id"])
    models = pl.read_parquet(root / "model_registry" / f"iter{gen:04d}.parquet")
    source = source_for(root)
    for i in range(index, (len(metadata) + BATCH - 1) // BATCH, stride):
        photons, detector, ids = source.read(metadata.slice(i * BATCH, BATCH))
        path = stage / "loglikeli" / f"score-{i:04d}.parquet"
        score(
            photons,
            detector,
            ids,
            zip(models["model_id"], models["model"].to_numpy()),
            path,
            top_k=2,
        )


def embed(root, gen):
    stage = root / f"iter{gen:04d}"
    metadata = pl.read_parquet(root / "selection.parquet", columns=["frame_id"])
    r = np.linalg.norm(source_for(root).det.coor, axis=1)
    radius = (int(np.ceil(r.min())) + 1, int(np.floor(r.max())) - 1)
    batches = (len(metadata) + BATCH - 1) // BATCH
    assert len(list((stage / "loglikeli").glob("score-*.parquet"))) == batches
    for i, batch in enumerate(metadata.iter_slices(BATCH)):
        path = stage / "loglikeli" / f"score-{i:04d}.parquet"
        frame_ids = pl.read_parquet(path, columns=["hit_id"])["hit_id"].unique().sort()
        assert np.array_equal(frame_ids, batch["frame_id"].sort())
    if gen:
        # EMCClassify automatically merges the preceding winner. Supply the
        # preceding runner-up as well to retain an exact cumulative top two.
        prior = pl.read_parquet(root / f"iter{gen - 1:04d}/max_loglikeli.parquet")
        prior.select(
            "hit_id",
            pl.col.second_model_id.alias("model_id"),
            pl.col.second_loglikeli.alias("loglikeli"),
        ).drop_nulls().write_parquet(stage / "loglikeli/previous-second.parquet")
    clcc.main(
        stage / "loglikeli",
        radius=radius,
        r_samples=70,
        theta_samples=100,
        random_state=333,
    )
    paths = [root / "model_registry" / f"iter{i:04d}.parquet" for i in range(gen + 1)]
    ids = (
        pl.read_parquet(paths, columns=["model_id"])
        .sort("model_id")["model_id"]
        .to_numpy()
    )
    assignments = pl.read_parquet(stage / "max_loglikeli.parquet")
    assignments = assignments.rename(
        {"models_evaluated": "retained_candidates"}
    ).with_columns(pl.lit(len(ids), dtype=pl.UInt32).alias("models_evaluated"))
    assignments.write_parquet(stage / "max_loglikeli.parquet")
    data = ef.read_obj_h5(stage / "loglikeli/cl.h5")
    assert np.array_equal(data["hit_id"], metadata["frame_id"].sort())
    assert np.array_equal(data["hit_id"], assignments["hit_id"])
    assert np.isfinite(data["clcc"]).all() and np.ptp(data["clcc"]) > 0
    assert np.isfinite(data["tsne"]).all() and np.ptp(data["tsne"], axis=0).min() > 0
    rows = np.searchsorted(ids, assignments["model_id"])
    assert np.array_equal(ids[rows], assignments["model_id"])
    assert np.array_equal(data["pattern_tsne"], data["tsne"][rows])
    assert assignments["loglikeli"].is_finite().all()
    if gen:
        assert np.array_equal(prior["hit_id"], assignments["hit_id"])
        assert (assignments["loglikeli"] >= prior["loglikeli"]).all()
    occupancy = (
        pl.DataFrame({"model_id": ids})
        .join(assignments.group_by("model_id").len(), on="model_id", how="left")
        .fill_null(0)
    )
    occupancy.write_csv(stage / "occupancy.csv")
    summary = {
        "attempted": sum(
            len(
                pl.read_parquet(
                    root / f"iter{i:04d}/quality/*.parquet", columns=["model_id"]
                )
            )
            for i in range(gen + 1)
        ),
        "registered": len(ids),
        "occupied": int((occupancy["len"] > 0).sum()),
        "hits": len(assignments),
        "clcc_radius": radius,
    }
    (stage / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


def pilot(root):
    reference = root
    root = reference / "pilot"
    root.mkdir(exist_ok=True)
    for name in ("detector.h5", "chunks"):
        if not (root / name).exists():
            (root / name).symlink_to((reference / name).resolve())
    metadata = pl.read_parquet(reference / "selection.parquet")
    metadata.write_parquet(root / "selection.parquet")
    fit(root, 0, 0)
    register(root, 0, pilot=True)
    training = pl.read_parquet(root / "chunks/chunk_000.parquet")
    sampled = (
        metadata.join(training, on="frame_id", how="anti")
        .sample(1024, seed=333)
        .sort("frame_id")
    )
    sampled.write_parquet(root / "selection.parquet")
    source = source_for(root)
    probe = sampled.sample(8, seed=333)
    photons, _, ids = source.read(probe.select("frame_id"))
    assert np.array_equal(ids, probe["frame_id"])
    np.testing.assert_array_equal(photons.sum(axis=1), probe["clean_photons_40_400"])
    geometry = ef.detector(BEAM / "geom/det_260626_v3_bin4.h5")
    radius = np.linalg.norm(geometry.coor, axis=1)
    keep = (geometry.mask == 0) & (radius >= 40) & (radius <= 400)
    pairs = json.loads((RELEASE / "detectors/detectors.json").read_text())
    keep[pairs[reference.name]["bin4_added"]] = False
    np.testing.assert_array_equal(source.pixels, keep)
    assert ef.detectors_allclose(
        source.det, ef.project_detector_to_2d(geometry[keep], pixel_space="real")
    )
    for row, (run, local) in enumerate(probe.select("run", "emc_id").iter_rows()):
        direct = ef.file_patterns(BEAM / f"emc/bin4/r{run:04d}.emc")[local]
        assert np.array_equal(photons[row], direct[source.pixels])
    score_rows(root, 0, 0, 1)
    embed(root, 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample")
    parser.add_argument(
        "stage", choices=["pilot", "fit", "register", "score", "embed", "next"]
    )
    parser.add_argument("generation", type=int)
    parser.add_argument("index", type=int, default=0, nargs="?")
    parser.add_argument("stride", type=int, default=1, nargs="?")
    args = parser.parse_args()
    if not (ROOT / "inputs.json").is_file():
        raise ValueError("Missing verified input manifest")
    if STUDY == "reject388":
        products = json.loads((ROOT / "inputs.json").read_text())["products"]
        for filename in ("excluded.parquet", f"{args.sample}/selection.parquet"):
            verify((ROOT / filename, products[filename]))
        rejected = pl.read_parquet(ROOT / "excluded.parquet", columns=["frame_id"])
        allowed = pl.read_parquet(
            ROOT / args.sample / "selection.parquet", columns=["frame_id"]
        )
        assert allowed.join(rejected, on="frame_id", how="semi").is_empty()
    root = ROOT / args.sample
    gen = args.generation
    if args.stage == "pilot":
        pilot(root)
    elif args.stage == "fit":
        for shard in range(args.index, bounds(gen)[1], args.stride):
            if STUDY == "reject388" and not gen:
                rel = f"{args.sample}/chunks/chunk_{shard:03d}.parquet"
                verify((ROOT / rel, products[rel]))
            fit(root, gen, shard)
    elif args.stage == "register":
        register(root, gen)
    elif args.stage == "score":
        score_rows(root, gen, args.index, args.stride)
    elif args.stage == "next":
        workflow.next(root, gen, 128, 8000, 0.5, 333 + 1009 * gen, id_column="frame_id")
        if STUDY == "reject388":
            for i in range(128):
                ids = pl.read_parquet(
                    root / f"iter{gen:04d}/patterns/{i:04d}.parquet",
                    columns=["frame_id"],
                )
                assert len(ids) == ids["frame_id"].n_unique() == 8000
                assert ids.join(allowed, on="frame_id", how="anti").is_empty()
    else:
        embed(root, gen)
