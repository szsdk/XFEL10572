"""Build compact per-frame event files from processed VDS detector data."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import h5py
import numpy as np

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config

DATA_PATH = "entry_1/instrument_1/detector_1/data"
ID_PATHS = ("entry_1/trainId", "entry_1/cellId", "entry_1/pulseId")


def event_path(config: PipelineConfig, run: int) -> Path:
    return config.events_dir / f"r{run:04d}_proc_events.h5"


def _calculate_module(args: tuple[Path, int, int, float, float, bool, bool]) -> np.ndarray:
    source, module, chunk_size, threshold, threshold_max, inner_asics, total_intensity = args
    with h5py.File(source, "r") as vds:
        detector = vds[DATA_PATH]
        result = np.empty(detector.shape[0], dtype=np.uint64)
        for start in range(0, detector.shape[0], chunk_size):
            stop = min(start + chunk_size, detector.shape[0])
            values = detector[start:stop, module]
            if inner_asics:
                values = values[:, -128:]
            if total_intensity:
                chunk_result = values.sum(axis=(1, 2), dtype=np.int64)
            else:
                chunk_result = ((values > threshold) & (values < threshold_max)).sum(
                    axis=(1, 2), dtype=np.uint64
                )
            result[start:stop] = chunk_result
    return result


def build_events(
    config: PipelineConfig,
    run: int,
    *,
    modules: tuple[int, ...] | None = None,
    threshold: float | None = None,
    threshold_max: float = np.inf,
    inner_asics: bool | None = None,
    total_intensity: bool = False,
    chunk_size: int = 128,
    workers: int | None = None,
    force: bool = False,
) -> Path:
    """Calculate event scores and write the reference-compatible HDF5 schema."""
    source = config.vds_dir / "proc" / f"r{run:04d}_proc.cxi"
    destination = event_path(config, run)
    if destination.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing event file: {destination}")
    if not source.is_file():
        raise FileNotFoundError(source)
    modules = modules or config.event_modules
    threshold = config.event_litpixel_threshold if threshold is None else threshold
    inner_asics = config.event_inner_asics if inner_asics is None else inner_asics
    if not modules or any(module < 0 or module >= 16 for module in modules):
        raise ValueError(f"Invalid AGIPD modules: {modules}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    workers = min(len(modules), os.cpu_count() or 1) if workers is None else workers
    if workers < 1:
        raise ValueError("workers must be positive")

    config.events_dir.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".tmp" + destination.suffix)
    temporary.unlink(missing_ok=True)
    try:
        with h5py.File(source, "r") as vds, h5py.File(temporary, "w") as output:
            detector = vds[DATA_PATH]
            if detector.ndim != 4 or tuple(detector.shape[1:]) != (16, 512, 128):
                raise ValueError(f"Unexpected detector shape: {detector.shape}")
            frames = detector.shape[0]
            entry = output.require_group("entry_1")
            score_name = "total_intens" if total_intensity else "litpixels"
            scores = entry.create_dataset(score_name, (len(modules), frames), dtype="u8")
            entry.create_dataset("modules", data=np.asarray(modules, dtype=np.int64))
            for path in ID_PATHS:
                entry.create_dataset(path.rsplit("/", 1)[1], data=vds[path][...])
            work = [
                (source, module, chunk_size, threshold, threshold_max, inner_asics, total_intensity)
                for module in modules
            ]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for module_index, result in enumerate(pool.map(_calculate_module, work)):
                    scores[module_index] = result
                    print(f"Calculated module {modules[module_index]} ({module_index + 1}/{len(modules)})")
            output.flush()
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Wrote {destination}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("-m", "--module", type=int, nargs="+")
    parser.add_argument("-t", "--threshold", type=float)
    parser.add_argument("--threshold-max", type=float, default=np.inf)
    parser.add_argument("--all-asics", action="store_true")
    parser.add_argument("--total-intensity", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("-n", "--workers", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_events(
        load_config(args.config), args.run,
        modules=tuple(args.module) if args.module else None,
        threshold=args.threshold, threshold_max=args.threshold_max,
        inner_asics=False if args.all_asics else None,
        total_intensity=args.total_intensity, chunk_size=args.chunk_size, workers=args.workers,
        force=args.force,
    )


if __name__ == "__main__":
    main()
