"""Prepare the cumulative multi-model EMC/CLCC reconstruction workflow."""

from __future__ import annotations

import argparse
import json
import os
import re
from itertools import count
from pathlib import Path

import emcfile
import numpy as np
import polars as pl
import yaml
from scipy.spatial import KDTree

from spb_pipeline.clcc_emc2d import (
    EMC2DArgs,
    LocalEMCHitIndices,
    PatternSelection,
)
from spb_pipeline.clcc_emc2d.workflow import (
    GPU_PREAMBLE,
    MIN_MODEL_DISK_COVERAGE,
    _chunk_sizes,
    _detector_for_binning,
    _valid_reconstructed_models,
)
from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.db import runs_for_sample

WORKFLOW_NAME = "clcc_emc2d_cumulative"


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _workdir(config, label: str) -> Path:
    return config.reconstruction_dir / WORKFLOW_NAME / label


def _atomic_write_parquet(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.write_parquet(temporary, compression="zstd", compression_level=3)
    os.replace(temporary, path)


def prepare_initial(
    config_path: Path,
    run_database: Path | None,
    sample: str | None,
    selected_hits: Path | None,
    label: str | None,
    datasets: int,
    models_per_job: int,
    iterations: int,
    seed: int,
    minimum_detector_radius: float = 15.0,
    maximum_detector_radius: float = 250.0,
    binning: int = 4,
) -> Path:
    """Create generation zero with workflow-global model IDs."""
    config = load_config(config_path)
    detector_file = _detector_for_binning(config, binning)
    database_path = config.emc_dir / "db.parquet"
    if not database_path.is_file():
        raise FileNotFoundError(f"Build the EMC database first: {database_path}")
    database = pl.read_parquet(database_path)

    if selected_hits is not None:
        selected = pl.read_parquet(selected_hits)
        identity_column = "hit_id" if "hit_id" in selected.columns else "frame_id"
        if identity_column not in selected.columns:
            raise ValueError(f"{selected_hits} does not contain hit_id or frame_id")
        frame_ids = selected.select(
            pl.col(identity_column).cast(pl.UInt64).alias("frame_id")
        )
        if frame_ids["frame_id"].null_count():
            raise ValueError(f"{selected_hits} contains null frame IDs")
        if frame_ids["frame_id"].n_unique() != frame_ids.height:
            raise ValueError(f"{selected_hits} contains duplicate frame IDs")
        frames = database.join(frame_ids, on="frame_id", how="inner").sort(
            "run", "emc_id"
        )
        if frames.height != frame_ids.height:
            missing = frame_ids.join(
                database.select("frame_id"), on="frame_id", how="anti"
            )
            raise ValueError(
                f"{missing.height} selected frame IDs are absent from {database_path}"
            )
        runs = frames["run"].unique().sort().to_list()
        selection_source = str(selected_hits.resolve())
    else:
        if sample is None:
            raise ValueError("Pass either selected_hits or sample")
        run_database = run_database or config.run_database_path
        runs = runs_for_sample(run_database, sample)
        frames = database.filter(pl.col("run").is_in(runs)).sort("run", "emc_id")
        selection_source = str(run_database.resolve())
    if frames.is_empty():
        raise ValueError("No EMC patterns found for the requested selection")
    if datasets < 1 or datasets > frames.height:
        raise ValueError("datasets must be between one and the selected frame count")

    default_label = _slug(sample) if sample else _slug(selected_hits.stem)
    workdir = _workdir(config, label or default_label)
    if (workdir / "iter0000" / "jobs.yaml").exists():
        raise FileExistsError(f"Refusing to overwrite existing workflow: {workdir}")
    chunks_dir = workdir / "chunks"
    models_dir = workdir / "iter0000" / "models"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    frames.select("run", "emc_id", "frame_id").write_parquet(
        workdir / "frame_id.parquet"
    )

    chunk_paths: list[Path] = []
    offset = 0
    for index, size in enumerate(_chunk_sizes(frames.height, datasets)):
        path = (chunks_dir / f"chunk_{index:03d}.parquet").resolve()
        frames.slice(offset, size).select("frame_id").write_parquet(path)
        chunk_paths.append(path)
        offset += size

    model_ids = count(0)
    jobs = {}
    for job_index, chunk_path in enumerate(chunk_paths):
        models = [next(model_ids) for _ in range(models_per_job)]
        args = EMC2DArgs(
            detector_fn=str(detector_file),
            pattern_fn=LocalEMCHitIndices(
                emc_dir=str(config.emc_dir if binning == 1 else config.emc_dir / "bin4"),
                bin=binning,
                patterns=PatternSelection(frame_ids_fn=str(chunk_path)),
            ),
            output_fn=str(models_dir / f"{min(models):05d}_{max(models):05d}.parquet"),
            num_iterations=iterations,
            models=models,
            num_single=0,
            seed=seed + job_index * 23,
            minimum_detector_radius=minimum_detector_radius,
            maximum_detector_radius=maximum_detector_radius,
        )
        jobs[f"emc2d_{job_index:03d}"] = {
            "command": "spb_pipeline.clcc_emc2d_cumulative.EMC2DArgs",
            "config": json.loads(args.model_dump_json()),
            "job_preamble": GPU_PREAMBLE,
        }

    manifest_path = workdir / "iter0000" / "jobs.yaml"
    manifest_path.write_text(
        yaml.safe_dump({"jobs": jobs}, sort_keys=False), encoding="utf-8"
    )
    (workdir / "selection.yaml").write_text(
        yaml.safe_dump(
            {
                "pipeline": WORKFLOW_NAME,
                "model_identity": "workflow-global",
                "assignment_state": "cumulative-best",
                "sample": sample,
                "selection_source": selection_source,
                "runs": runs,
                "patterns": frames.height,
                "detector": str(detector_file),
                "binning": binning,
                "datasets": datasets,
                "models_per_job": models_per_job,
                "iterations": iterations,
                "seed": seed,
                "minimum_detector_radius": minimum_detector_radius,
                "maximum_detector_radius": maximum_detector_radius,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {len(jobs)} initial reconstruction jobs to {manifest_path}")
    return manifest_path


def validate_and_register(config_path: Path, label: str, iteration: int) -> Path:
    """Validate one generation and atomically add it to the model registry."""
    config = load_config(config_path)
    workdir = _workdir(config, label)
    iteration_dir = workdir / f"iter{iteration:04d}"
    model_paths = sorted((iteration_dir / "models").glob("*.parquet"))
    if not model_paths:
        raise FileNotFoundError(f"No reconstructed models in {iteration_dir / 'models'}")
    # Likelihood array tasks are serialized before this stage runs.  Create
    # their output directory here, after reconstruction has succeeded but
    # before any scorer starts writing its Parquet result.
    (iteration_dir / "loglikeli").mkdir(parents=True, exist_ok=True)
    models = pl.read_parquet(model_paths).sort("model_id")
    source_ids = models["model_id"].to_list()
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Reconstructed model IDs are not unique")
    if source_ids != list(range(min(source_ids), max(source_ids) + 1)):
        raise ValueError("Reconstructed model IDs must be contiguous within a generation")

    arrays = models["model"].to_numpy()
    accepted, nonzero_in_disk, disk_pixels = _valid_reconstructed_models(arrays)
    if not accepted.any():
        raise ValueError(
            "Every reconstructed model failed validation: "
            f"required {MIN_MODEL_DISK_COVERAGE:.0%} of {disk_pixels} disk pixels"
        )
    validated = models.filter(pl.Series(accepted)).with_columns(
        pl.col("model_id").alias("source_model_id"),
        pl.lit(iteration).cast(pl.UInt32).alias("generation"),
    )

    registry_dir = workdir / "model_registry"
    registry_path = registry_dir / f"iter{iteration:04d}.parquet"
    other_paths = sorted(
        path for path in registry_dir.glob("iter*.parquet") if path != registry_path
    )
    if other_paths:
        other_ids = set(pl.read_parquet(other_paths, columns=["model_id"])["model_id"])
        overlap = sorted(other_ids.intersection(validated["model_id"].to_list()))
        if overlap:
            raise ValueError(f"Global model IDs overlap the existing registry: {overlap}")
    _atomic_write_parquet(validated, registry_path)

    rejected = models.filter(pl.Series(~accepted))["model_id"].to_list()
    print(
        f"Registered {validated.height}/{models.height} generation-{iteration} models "
        f"at {registry_path}; disk nonzero range "
        f"{nonzero_in_disk.min()}-{nonzero_in_disk.max()}"
    )
    if rejected:
        print(f"Rejected model IDs: {rejected}")
    return registry_path


def _next_global_model_id(workdir: Path) -> int:
    paths = sorted((workdir / "model_registry").glob("iter*.parquet"))
    if not paths:
        raise FileNotFoundError("No registered models; finish the previous generation first")
    return int(pl.read_parquet(paths, columns=["model_id"])["model_id"].max()) + 1


def prepare_next_iteration(
    config_path: Path,
    label: str,
    iteration: int,
    datasets: int = 128,
    patterns_per_dataset: int = 15000,
    models_per_job: int = 4,
    reconstruction_iterations: int = 80,
    sigma: float = 0.5,
    seed: int = 333,
    minimum_detector_radius: float = 15.0,
    maximum_detector_radius: float = 250.0,
    binning: int = 4,
    model_start: int | None = None,
) -> Path:
    """Sample the cumulative embedding and prepare the next model generation."""
    if iteration < 1:
        raise ValueError("The next t-SNE-resampled iteration must be >= 1")
    config = load_config(config_path)
    detector_file = _detector_for_binning(config, binning)
    workdir = _workdir(config, label)
    previous_clcc = workdir / f"iter{iteration - 1:04d}" / "loglikeli" / "cl.h5"
    if not previous_clcc.is_file():
        raise FileNotFoundError(previous_clcc)
    result = emcfile.read_obj_h5(previous_clcc)
    points = np.asarray(result["pattern_tsne"])
    frame_ids = np.asarray(result["hit_id"], dtype=np.uint64)
    finite = np.all(np.isfinite(points), axis=1)
    points, frame_ids = points[finite], frame_ids[finite]
    if len(points) < patterns_per_dataset:
        raise ValueError(
            f"Only {len(points)} finite t-SNE points; cannot select {patterns_per_dataset}"
        )

    output_dir = workdir / f"iter{iteration:04d}"
    pattern_dir = output_dir / "patterns"
    model_dir = output_dir / "models"
    pattern_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    noisy_points = points + rng.normal(0.0, sigma, points.shape)
    tree = KDTree(noisy_points)
    pattern_paths = []
    for index in range(datasets):
        centre = noisy_points[rng.integers(0, len(noisy_points))]
        _, indices = tree.query(centre, k=patterns_per_dataset)
        path = (pattern_dir / f"{index:04d}.parquet").resolve()
        pl.DataFrame({"frame_id": frame_ids[np.atleast_1d(indices)]}).sort(
            "frame_id"
        ).write_parquet(path)
        pattern_paths.append(path)

    model_start = _next_global_model_id(workdir) if model_start is None else model_start
    model_ids = count(model_start)
    jobs = {}
    for job_index, pattern_path in enumerate(pattern_paths):
        ids = [next(model_ids) for _ in range(models_per_job)]
        args = EMC2DArgs(
            detector_fn=str(detector_file),
            pattern_fn=LocalEMCHitIndices(
                emc_dir=str(config.emc_dir if binning == 1 else config.emc_dir / "bin4"),
                bin=binning,
                patterns=PatternSelection(frame_ids_fn=str(pattern_path)),
            ),
            output_fn=str(model_dir / f"{min(ids):05d}_{max(ids):05d}.parquet"),
            num_iterations=reconstruction_iterations,
            models=ids,
            num_single=0,
            seed=seed + job_index * 23,
            minimum_detector_radius=minimum_detector_radius,
            maximum_detector_radius=maximum_detector_radius,
        )
        jobs[f"emc2d_{job_index:03d}"] = {
            "command": "spb_pipeline.clcc_emc2d_cumulative.EMC2DArgs",
            "config": json.loads(args.model_dump_json()),
            "job_preamble": GPU_PREAMBLE,
        }
    path = output_dir / "jobs.yaml"
    path.write_text(yaml.safe_dump({"jobs": jobs}, sort_keys=False), encoding="utf-8")
    print(
        f"Wrote {len(jobs)} generation-{iteration} jobs for global model IDs "
        f"{model_start}-{model_start + datasets * models_per_job - 1} to {path}"
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-database", type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--sample")
    selection.add_argument("--selected-hits", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--datasets", type=int, default=32)
    parser.add_argument("--models-per-job", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--seed", type=int, default=333)
    parser.add_argument("--minimum-detector-radius", type=float, default=15.0)
    parser.add_argument("--maximum-detector-radius", type=float, default=250.0)
    parser.add_argument("--bin", dest="binning", type=int, choices=(1, 4), default=4)
    args = parser.parse_args()
    prepare_initial(
        args.config, args.run_database, args.sample, args.selected_hits, args.label,
        args.datasets, args.models_per_job, args.iterations, args.seed,
        args.minimum_detector_radius, args.maximum_detector_radius, args.binning,
    )


def main_validate() -> None:
    parser = argparse.ArgumentParser(description="Validate and register new models.")
    parser.add_argument("label")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--iteration", required=True, type=int)
    args = parser.parse_args()
    validate_and_register(args.config, args.label, args.iteration)


def main_next() -> None:
    parser = argparse.ArgumentParser(description="Prepare a cumulative CLCC generation.")
    parser.add_argument("label")
    parser.add_argument("--iteration", required=True, type=int)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--datasets", type=int, default=128)
    parser.add_argument("--patterns-per-dataset", type=int, default=15000)
    parser.add_argument("--models-per-job", type=int, default=4)
    parser.add_argument("--reconstruction-iterations", type=int, default=80)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=333)
    parser.add_argument("--minimum-detector-radius", type=float, default=15.0)
    parser.add_argument("--maximum-detector-radius", type=float, default=250.0)
    parser.add_argument("--bin", dest="binning", type=int, choices=(1, 4), default=4)
    parser.add_argument("--model-start", type=int)
    args = parser.parse_args()
    prepare_next_iteration(
        args.config, args.label, args.iteration, args.datasets,
        args.patterns_per_dataset, args.models_per_job,
        args.reconstruction_iterations, args.sigma, args.seed,
        args.minimum_detector_radius, args.maximum_detector_radius,
        args.binning, args.model_start,
    )


if __name__ == "__main__":
    main()
