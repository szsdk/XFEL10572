"""Prepare the iterative multi-model EMC/CLCC reconstruction workflow.

This is the reusable counterpart of the p010482 ``clcc_kcsa_s3_50ms``
runtime.  Generated frame selections, models, logs, and manifests live below
the configured reconstruction directory rather than in the source tree.
"""

from __future__ import annotations

import argparse
import csv
import emcfile
import json
from itertools import count
from pathlib import Path
import re

import polars as pl
import numpy as np
from scipy.spatial import KDTree
import yaml

from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.reconstruction.clcc_emc2d import (
    EMC2DArgs,
    LocalEMCHitIndices,
    LogLikeliArgs,
    ModelRange,
    PatternSelection,
)


GPU_PREAMBLE = {
    "output": "log/slurm/%j.out",
    "partition": "allgpu",
    "constraint": "GPU,A100|V100|P100",
    "kill-on-invalid-dep": "yes",
    "ntasks": 1,
    "cpus-per-task": 1,
    "time": "02:00:00",
    "mem": "85G",
    "dependency": ["START"],
}


def _sample_runs(run_info: Path, sample: str) -> list[int]:
    lines = run_info.read_text(encoding="utf-8-sig").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Run No."))
    return [
        int(row["Run No."])
        for row in csv.DictReader(lines[start:])
        if row.get("Sample") == sample
    ]


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _chunk_sizes(items: int, chunks: int) -> list[int]:
    quotient, remainder = divmod(items, chunks)
    return [quotient + (index < remainder) for index in range(chunks)]


def prepare_initial(
    config_path: Path,
    run_info: Path | None,
    sample: str | None,
    selected_hits: Path | None,
    label: str | None,
    datasets: int,
    models_per_job: int,
    iterations: int,
    seed: int,
) -> Path:
    config = load_config(config_path)
    if config.reconstruction_detector_file is None:
        raise ValueError("Configure a bin4 reconstruction_detector_file")
    database_path = config.emc_dir / "db.parquet"
    if not database_path.is_file():
        raise FileNotFoundError(f"Build the EMC database first: {database_path}")
    database = pl.read_parquet(database_path)
    if selected_hits is not None:
        selected = pl.read_parquet(selected_hits)
        if "hit_id" not in selected.columns:
            raise ValueError(f"{selected_hits} does not contain a hit_id column")
        frame_ids = selected.select(
            pl.col("hit_id").cast(pl.UInt64).alias("frame_id")
        )
        if frame_ids["frame_id"].null_count():
            raise ValueError(f"{selected_hits} contains null hit_id values")
        if frame_ids["frame_id"].n_unique() != frame_ids.height:
            raise ValueError(f"{selected_hits} contains duplicate hit_id values")
        frames = database.join(frame_ids, on="frame_id", how="inner").sort(
            "run", "emc_id"
        )
        if frames.height != frame_ids.height:
            missing = frame_ids.join(database.select("frame_id"), on="frame_id", how="anti")
            raise ValueError(
                f"{missing.height} selected hit_id values are absent from {database_path}"
            )
        runs = frames["run"].unique().sort().to_list()
        selection_source = str(selected_hits.resolve())
    else:
        if run_info is None or sample is None:
            raise ValueError("Pass either selected_hits or both run_info and sample")
        runs = _sample_runs(run_info, sample)
        frames = database.filter(pl.col("run").is_in(runs)).sort("run", "emc_id")
        selection_source = str(run_info.resolve())
    if frames.is_empty():
        raise ValueError("No EMC patterns found for the requested selection")

    default_label = _slug(sample) if sample else _slug(selected_hits.stem)
    workdir = config.reconstruction_dir / "clcc_emc2d" / (label or default_label)
    if (workdir / "iter0000" / "jobs.yaml").exists():
        raise FileExistsError(f"Refusing to overwrite existing workflow: {workdir}")
    chunks_dir = workdir / "chunks"
    models_dir = workdir / "iter0000" / "models"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    frames.select("run", "emc_id", "frame_id").write_parquet(workdir / "frame_id.parquet")

    chunk_paths = []
    offset = 0
    for index, size in enumerate(_chunk_sizes(frames.height, datasets)):
        path = (chunks_dir / f"chunk_{index:03d}.parquet").resolve()
        frames.slice(offset, size).select("frame_id").write_parquet(path)
        chunk_paths.append(path)
        offset += size

    model_ids = count()
    jobs = {}
    for job_index, chunk_path in enumerate(chunk_paths):
        models = [next(model_ids) for _ in range(models_per_job)]
        args = EMC2DArgs(
            detector_fn=str(config.reconstruction_detector_file),
            pattern_fn=LocalEMCHitIndices(
                emc_dir=str(config.emc_dir / "bin4"),
                bin=4,
                patterns=PatternSelection(frame_ids_fn=str(chunk_path)),
            ),
            output_fn=str(models_dir / f"{min(models):05d}_{max(models):05d}.parquet"),
            num_iterations=iterations,
            models=models,
            num_single=0,
            seed=seed + job_index * 23,
        )
        jobs[f"emc2d_{job_index:03d}"] = {
            "command": "spb_pipeline.reconstruction.clcc_emc2d.EMC2DArgs",
            "config": json.loads(args.model_dump_json()),
            "job_preamble": GPU_PREAMBLE,
        }
    manifest = {"jobs": jobs}
    path = workdir / "iter0000" / "jobs.yaml"
    path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    (workdir / "selection.yaml").write_text(
        yaml.safe_dump(
            {
                "sample": sample,
                "selection_source": selection_source,
                "runs": runs,
                "patterns": frames.height,
                "detector": str(config.reconstruction_detector_file),
                "datasets": datasets,
                "models_per_job": models_per_job,
                "iterations": iterations,
                "seed": seed,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    print(f"Selected {frames.height} patterns from {len(runs)} runs")
    print(f"Wrote {len(jobs)} initial reconstruction jobs to {path}")
    return path


def prepare_likelihood(config_path: Path, label: str, iteration: int = 0) -> Path:
    """Score all selected frames against one iteration's reconstructed models."""
    config = load_config(config_path)
    if config.reconstruction_detector_file is None:
        raise ValueError("Configure a bin4 reconstruction_detector_file")
    workdir = config.reconstruction_dir / "clcc_emc2d" / label
    iteration_dir = workdir / f"iter{iteration:04d}"
    model_paths = sorted((iteration_dir / "models").glob("*.parquet"))
    if not model_paths:
        raise FileNotFoundError(f"No reconstructed models in {iteration_dir / 'models'}")
    models = pl.read_parquet(model_paths).sort("model_id")
    source_model_ids = models["model_id"].to_list()
    if source_model_ids != list(range(min(source_model_ids), max(source_model_ids) + 1)):
        raise ValueError("Model IDs must be unique and contiguous")
    arrays = models["model"].to_numpy()
    zero_counts = (arrays.reshape(len(arrays), -1) == 0).sum(axis=1)
    accepted = np.all(np.isfinite(arrays.reshape(len(arrays), -1)), axis=1) & (
        zero_counts < 40980
    )
    if not accepted.any():
        raise ValueError("Every reconstructed model failed finite/zero-pixel validation")
    rejected = models.filter(pl.Series(~accepted))["model_id"].to_list()
    validated_model_dir = iteration_dir / "models_validated"
    validated_model_dir.mkdir(parents=True, exist_ok=True)
    validated_model_path = validated_model_dir / "models.parquet"
    validated_models = (
        models.filter(pl.Series(accepted))
        .rename({"model_id": "source_model_id"})
        .with_row_index("model_id")
    )
    validated_models.write_parquet(validated_model_path)
    if rejected:
        print(
            f"Rejected {len(rejected)} models at the finite/zero-pixel quality gate: "
            f"{rejected}"
        )
    model_ids = validated_models["model_id"].to_list()

    chunks = sorted((workdir / "chunks").glob("chunk_*.parquet"))
    if not chunks:
        raise FileNotFoundError(f"No frame chunks in {workdir / 'chunks'}")
    output_dir = iteration_dir / "loglikeli"
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = {}
    model_range = ModelRange(start=min(model_ids), end=max(model_ids) + 1)
    for chunk in chunks:
        args = LogLikeliArgs(
            detector_fn=str(config.reconstruction_detector_file),
            pattern_fn=LocalEMCHitIndices(
                emc_dir=str(config.emc_dir / "bin4"),
                bin=4,
                patterns=PatternSelection(frame_ids_fn=str(chunk.resolve())),
            ),
            output_fn=str(output_dir / f"{chunk.stem}_{model_range.start:05d}_{model_range.end:05d}.parquet"),
            model_files_glob=str(validated_model_dir / "*.parquet"),
            models=model_range,
        )
        name = f"loglikeli_{chunk.stem}"
        jobs[name] = {
            "command": "spb_pipeline.reconstruction.clcc_emc2d.LogLikeliArgs",
            "config": json.loads(args.model_dump_json()),
            "job_preamble": GPU_PREAMBLE,
        }

    clcc_preamble = dict(GPU_PREAMBLE)
    clcc_preamble["dependency"] = list(jobs)
    clcc_preamble["time"] = "04:00:00"
    jobs["clcc"] = {
        "command": "shell",
        "config": {
            "sh": f"""
cd {Path.cwd()}
source /etc/profile.d/modules.sh
module load maxwell openmpi/5.0.3
export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-1}}
uv run python -m fire spb_pipeline.reconstruction.clcc_emc2d.clcc main {output_dir} {validated_model_dir}
"""
        },
        "job_preamble": clcc_preamble,
    }
    path = iteration_dir / "loglikeli_jobs.yaml"
    path.write_text(yaml.safe_dump({"jobs": jobs}, sort_keys=False), encoding="utf-8")
    print(f"Wrote {len(chunks)} likelihood jobs and one dependent CLCC job to {path}")
    return path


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
) -> Path:
    """Sample local t-SNE neighbourhoods and prepare the next model ensemble."""
    if iteration < 1:
        raise ValueError("The next t-SNE-resampled iteration must be >= 1")
    config = load_config(config_path)
    if config.reconstruction_detector_file is None:
        raise ValueError("Configure a bin4 reconstruction_detector_file")
    workdir = config.reconstruction_dir / "clcc_emc2d" / label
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

    model_ids = count()
    jobs = {}
    for job_index, pattern_path in enumerate(pattern_paths):
        models = [next(model_ids) for _ in range(models_per_job)]
        args = EMC2DArgs(
            detector_fn=str(config.reconstruction_detector_file),
            pattern_fn=LocalEMCHitIndices(
                emc_dir=str(config.emc_dir / "bin4"),
                bin=4,
                patterns=PatternSelection(frame_ids_fn=str(pattern_path)),
            ),
            output_fn=str(model_dir / f"{min(models):05d}_{max(models):05d}.parquet"),
            num_iterations=reconstruction_iterations,
            models=models,
            num_single=0,
            seed=seed + job_index * 23,
        )
        jobs[f"emc2d_{job_index:03d}"] = {
            "command": "spb_pipeline.reconstruction.clcc_emc2d.EMC2DArgs",
            "config": json.loads(args.model_dump_json()),
            "job_preamble": GPU_PREAMBLE,
        }
    path = output_dir / "jobs.yaml"
    path.write_text(yaml.safe_dump({"jobs": jobs}, sort_keys=False), encoding="utf-8")
    print(
        f"Wrote {len(jobs)} iteration-{iteration} jobs with "
        f"{patterns_per_dataset} locally sampled patterns each to {path}"
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-info", type=Path, default=Path("run_info.csv"))
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--sample")
    selection.add_argument("--selected-hits", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--datasets", type=int, default=32)
    parser.add_argument("--models-per-job", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--seed", type=int, default=333)
    args = parser.parse_args()
    prepare_initial(
        args.config,
        args.run_info,
        args.sample,
        args.selected_hits,
        args.label,
        args.datasets,
        args.models_per_job,
        args.iterations,
        args.seed,
    )


def main_likelihood() -> None:
    parser = argparse.ArgumentParser(description="Prepare likelihood and CLCC jobs.")
    parser.add_argument("label")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--iteration", type=int, default=0)
    args = parser.parse_args()
    prepare_likelihood(args.config, args.label, args.iteration)


def main_next() -> None:
    parser = argparse.ArgumentParser(description="Prepare a t-SNE-resampled EMC iteration.")
    parser.add_argument("label")
    parser.add_argument("--iteration", required=True, type=int)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--datasets", type=int, default=128)
    parser.add_argument("--patterns-per-dataset", type=int, default=15000)
    parser.add_argument("--models-per-job", type=int, default=4)
    parser.add_argument("--reconstruction-iterations", type=int, default=80)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=333)
    args = parser.parse_args()
    prepare_next_iteration(
        args.config,
        args.label,
        args.iteration,
        args.datasets,
        args.patterns_per_dataset,
        args.models_per_job,
        args.reconstruction_iterations,
        args.sigma,
        args.seed,
    )


if __name__ == "__main__":
    main()
