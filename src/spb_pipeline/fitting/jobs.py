"""Prepare reproducible JobHelper manifests for bipyramid MCMC fitting."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import emcfile
import polars as pl
import yaml

from spb_pipeline.config import DEFAULT_CONFIG, load_config

from .mcmc import MCMCJobArgs
from .models import (
    X_RAY_WAVELENGTH_NM,
    build_five_fold_bipyramid_model,
    build_generalized_bipyramid_model,
    nm_to_model_length,
)


def _selected_frames(selected_hits: Path, database_fn: Path) -> pl.DataFrame:
    selected = pl.read_parquet(selected_hits)
    source_column = "hit_id" if "hit_id" in selected.columns else "frame_id"
    if source_column not in selected.columns:
        raise ValueError("selected hits must contain hit_id or frame_id")
    frames = selected.rename({source_column: "frame_id"}).select(
        pl.col("frame_id").cast(pl.UInt64),
        *[pl.col(c) for c in selected.columns if c != source_column],
    )
    if (
        frames["frame_id"].null_count()
        or frames["frame_id"].n_unique() != frames.height
    ):
        raise ValueError("selected frame IDs must be non-null and unique")
    database = pl.read_parquet(database_fn)
    missing = frames.select("frame_id").join(
        database.select("frame_id"), on="frame_id", how="anti"
    )
    if missing.height:
        raise ValueError(
            f"{missing.height} selected frames are absent from {database_fn}"
        )
    return frames.join(database, on="frame_id", how="left", maintain_order="left")


def prepare_jobs(
    *,
    config_path: Path,
    selected_hits: Path,
    label: str,
    frames_per_job: int,
    num_steps: int,
    samples_per_step: int,
    time_limit: str,
    model_kind: str = "fivefold",
    n_edges: int = 5,
    segments_per_half: int = 4,
    partition: str = "allgpu",
    overwrite: bool = False,
) -> Path:
    if frames_per_job <= 0:
        raise ValueError("frames_per_job must be positive")
    config = load_config(config_path)
    detector_fn = config.reconstruction_detector_file
    if detector_fn is None or not detector_fn.is_file():
        raise FileNotFoundError(
            f"bin-4 reconstruction detector not found: {detector_fn}"
        )
    detector_ewald_radius = float(emcfile.detector(detector_fn).ewald_rad)
    if not math.isfinite(detector_ewald_radius) or detector_ewald_radius <= 0:
        raise ValueError(f"Invalid detector ewald radius: {detector_ewald_radius}")
    database_fn = config.emc_dir / "db.parquet"
    if not database_fn.is_file():
        raise FileNotFoundError(database_fn)

    workdir = config.reconstruction_dir.parent / "fitting" / label
    manifest = workdir / "jobs.yaml"
    if manifest.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing manifest: {manifest}")
    chunks_dir = workdir / "chunks"
    output_dir = workdir / "output"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = _selected_frames(selected_hits, database_fn)
    frames.write_parquet(workdir / "selected_frames.parquet", compression="zstd")
    n_chunks = math.ceil(frames.height / frames_per_job)
    # Balance all chunks instead of leaving a potentially tiny final job.  The
    # requested size is an upper target; balanced jobs make substantially
    # better use of scarce GPU allocations and match the reference workflow's
    # large per-run fitting inputs.
    chunk_size, oversized_chunks = divmod(frames.height, n_chunks)
    if model_kind == "fivefold":
        model = build_five_fold_bipyramid_model(
            wavelength_nm=X_RAY_WAVELENGTH_NM,
            ewald_radius=detector_ewald_radius,
        )
    elif model_kind == "generalized":
        model = build_generalized_bipyramid_model(
            wavelength_nm=X_RAY_WAVELENGTH_NM,
            ewald_radius=detector_ewald_radius,
            n_edges=n_edges,
            segments_per_half=segments_per_half,
        )
    else:
        raise ValueError(f"unknown model_kind: {model_kind}")
    preamble = {
        "output": "log/slurm/%j.out",
        "partition": partition,
        "constraint": "GPU,A100|V100|P100",
        "kill-on-invalid-dep": "yes",
        "ntasks": 1,
        "cpus-per-task": 1,
        "time": time_limit,
        "mem": "85G",
        "dependency": ["START"],
    }
    jobs: dict[str, dict] = {}
    offset = 0
    for chunk_id in range(n_chunks):
        size = chunk_size + (chunk_id < oversized_chunks)
        chunk = frames.slice(offset, size)
        offset += size
        chunk_fn = (chunks_dir / f"chunk_{chunk_id:04d}.parquet").resolve()
        chunk.write_parquet(chunk_fn, compression="zstd")
        output_fn = (output_dir / f"result_{chunk_id:04d}.parquet").resolve()
        config_payload = MCMCJobArgs.model_validate(
            {
                "detector_fn": str(detector_fn.resolve()),
                "pattern": {
                    "database_fn": str(database_fn.resolve()),
                    "emc_dir": str(config.emc_dir.resolve()),
                    "frame_id_fn": str(chunk_fn),
                    "bin": 4,
                },
                "mcmc_model": model.model_dump(),
                "output_fn": str(output_fn),
                "num_steps": num_steps,
                "samples_per_step": samples_per_step,
                "log_step": min(100, num_steps),
                "metric": "Poisson",
                "backend": "gpu",
            }
        ).model_dump()
        jobs[f"mcmc_{chunk_id:04d}"] = {
            "command": "spb_pipeline.fitting.MCMCJobArgs",
            "config": config_payload,
            "job_preamble": preamble,
        }

    manifest.write_text(
        yaml.safe_dump({"jobs": jobs}, sort_keys=False), encoding="utf-8"
    )
    provenance = {
        "selected_hits": str(selected_hits.resolve()),
        "selected_frames": frames.height,
        "runs": frames["run"].n_unique(),
        "detector": str(detector_fn.resolve()),
        "binning": 4,
        "model": {
            "kind": model_kind,
            "symmetry": 5,
            "n_edges": n_edges if model_kind == "generalized" else 5,
            "segments_per_half": (
                segments_per_half if model_kind == "generalized" else 1
            ),
            "coordinate_convention": "physical_nm / (wavelength_nm * ewald_radius)",
            "wavelength_nm": X_RAY_WAVELENGTH_NM,
            "ewald_radius": detector_ewald_radius,
            "length_nm": 100.0,
            "diameter_nm": 30.0,
            "tip_diameter_nm": 6.0,
            "length_model": nm_to_model_length(
                100, X_RAY_WAVELENGTH_NM, detector_ewald_radius
            ),
            "diameter_model": nm_to_model_length(
                30, X_RAY_WAVELENGTH_NM, detector_ewald_radius
            ),
            "tip_diameter_model": nm_to_model_length(
                6, X_RAY_WAVELENGTH_NM, detector_ewald_radius
            ),
            "tips": "flat pentagonal truncations",
            "bend_angle_initial_rad": 0.0,
            "twist_angle_initial_rad": 0.0,
            "corner_truncation_initial": (
                0.15 if model_kind == "generalized" else 0.0
            ),
        },
        "mcmc": {
            "num_steps": num_steps,
            "samples_per_step": samples_per_step,
            "metric": "Poisson",
            "frames_per_job": frames_per_job,
            "chunk_size_min": chunk_size,
            "chunk_size_max": chunk_size + bool(oversized_chunks),
            "jobs": n_chunks,
            "partition": partition,
            "time_limit": time_limit,
        },
    }
    (workdir / "selection.yaml").write_text(
        yaml.safe_dump(provenance, sort_keys=False), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--selected-hits", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--frames-per-job", type=int, default=35_000)
    parser.add_argument("--num-steps", type=int, default=2000)
    parser.add_argument("--samples-per-step", type=int, default=512)
    parser.add_argument("--time", default="02:00:00")
    parser.add_argument("--model", choices=("fivefold", "generalized"), default="fivefold")
    parser.add_argument("--n-edges", type=int, default=5)
    parser.add_argument("--segments-per-half", type=int, default=4)
    parser.add_argument("--partition", default="allgpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    path = prepare_jobs(
        config_path=args.config,
        selected_hits=args.selected_hits,
        label=args.label,
        frames_per_job=args.frames_per_job,
        num_steps=args.num_steps,
        samples_per_step=args.samples_per_step,
        time_limit=args.time,
        model_kind=args.model,
        n_edges=args.n_edges,
        segments_per_half=args.segments_per_half,
        partition=args.partition,
        overwrite=args.overwrite,
    )
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
