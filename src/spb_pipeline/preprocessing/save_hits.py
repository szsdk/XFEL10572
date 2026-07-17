"""Export REDU-classified VDS hits in sparse EMC format using :mod:`emcfile`."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import shutil
import tempfile
import time

import emcfile
import h5py
import numpy as np

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config
from spb_pipeline.vds.hit_flags import IS_HIT_PATH

DATA_PATH = "entry_1/instrument_1/detector_1/data"
MODULE_SHAPE = (512, 128)
N_MODULES = 16


def vds_path(config: PipelineConfig, run: int) -> Path:
    return config.vds_dir / "proc" / f"r{run:04d}_proc.cxi"


def hit_indices_from_vds(source: h5py.File) -> np.ndarray:
    """Return ordered VDS indices whose validated REDU flag is set."""
    frame_count = source[DATA_PATH].shape[0]
    flags = np.asarray(source[IS_HIT_PATH], dtype=np.uint8)
    if flags.shape != (frame_count,):
        raise ValueError(
            f"{IS_HIT_PATH} must have shape ({frame_count},), got {flags.shape}"
        )
    if not np.all((flags == 0) | (flags == 1)):
        raise ValueError(f"{IS_HIT_PATH} contains values other than 0 and 1")
    return np.flatnonzero(flags).astype(np.uint64)


def _empty_patterns(num_pix: int) -> emcfile.PatternsSOne:
    return emcfile.PatternsSOne(
        num_pix,
        np.empty(0, dtype=np.uint32),
        np.empty(0, dtype=np.uint32),
        np.empty(0, dtype=np.uint32),
        np.empty(0, dtype=np.uint32),
        np.empty(0, dtype=np.int32),
    )


def _write_collector_atomic(
    collector: emcfile.PatternsSOneCollector,
    destination: Path,
    num_pix: int,
) -> None:
    temporary = destination.with_name(destination.stem + ".tmp" + destination.suffix)
    temporary.unlink(missing_ok=True)
    patterns = collector.pattern_list()
    if patterns:
        emcfile.write_patterns(patterns, temporary, overwrite=False)
    else:
        _empty_patterns(num_pix).write(temporary)
    os.replace(temporary, destination)


def _convert_chunk(
    source: Path,
    indices: np.ndarray,
    adu_per_photon: float,
    full_path: Path,
    binned_path: Path,
) -> tuple[Path, Path, int]:
    """Read and photonize one ordered slice of hits in an isolated process."""
    full = emcfile.PatternsSOneCollector(max_buffer_size=8)
    binned = emcfile.PatternsSOneCollector(max_buffer_size=8)
    with h5py.File(source, "r") as handle:
        data = handle[DATA_PATH]
        for index in indices:
            frame = data[int(index)]
            photons = np.clip(np.rint(frame / adu_per_photon - 0.3), 0, None).astype(
                np.int32
            )
            full.append(photons)
            binned.append(photons.reshape(16, 128, 4, 32, 4).sum(axis=(2, 4)))
    full.write(full_path)
    binned.write(binned_path)
    return full_path, binned_path, len(indices)


def _write_chunks_atomic(paths: list[Path], destination: Path) -> None:
    """Stream ordered sparse chunk files into one atomically replaced EMC."""
    temporary = destination.with_name(destination.stem + ".tmp" + destination.suffix)
    temporary.unlink(missing_ok=True)
    patterns = [emcfile.PatternsSOneEMC(path) for path in paths]
    emcfile.write_patterns(patterns, temporary, overwrite=False)
    os.replace(temporary, destination)


def _parallel_convert(
    source: Path,
    hit_indices: np.ndarray,
    adu_per_photon: float,
    output: Path,
    binned_output: Path,
    workers: int,
) -> None:
    """Convert contiguous hit-list slices concurrently and merge in order."""
    workers = max(1, min(workers, len(hit_indices)))
    scratch_root = output.parent / ".save_hits_tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix=output.stem + "_", dir=scratch_root))
    chunks = [chunk for chunk in np.array_split(hit_indices, workers) if len(chunk)]
    started = time.monotonic()
    try:
        futures = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for position, indices in enumerate(chunks):
                full_path = temporary_dir / f"full_{position:03d}.emc"
                binned_path = temporary_dir / f"bin4_{position:03d}.emc"
                future = pool.submit(
                    _convert_chunk,
                    source,
                    indices,
                    adu_per_photon,
                    full_path,
                    binned_path,
                )
                futures[future] = position
            for future in as_completed(futures):
                _, _, count = future.result()
                print(
                    f"Finished chunk {futures[future] + 1}/{len(chunks)} "
                    f"({count} frames)"
                )
        full_paths = [temporary_dir / f"full_{i:03d}.emc" for i in range(len(chunks))]
        binned_paths = [temporary_dir / f"bin4_{i:03d}.emc" for i in range(len(chunks))]
        _write_chunks_atomic(full_paths, output)
        _write_chunks_atomic(binned_paths, binned_output)
        elapsed = time.monotonic() - started
        print(
            f"Converted {len(hit_indices)} frames with {workers} workers ({len(hit_indices) / elapsed:.2f} Hz)"
        )
    finally:
        shutil.rmtree(temporary_dir, ignore_errors=True)


def export_run(
    config: PipelineConfig,
    run: int,
    force: bool = False,
    workers: int | None = None,
) -> tuple[Path, Path, int]:
    source = vds_path(config, run)
    output = config.emc_dir / f"r{run:04d}.emc"
    binned_output = config.emc_dir / "bin4" / f"r{run:04d}.emc"
    if not source.is_file():
        raise FileNotFoundError(source)
    existing = [path for path in (output, binned_output) if path.exists()]
    if existing and not force:
        raise FileExistsError(f"Refusing to overwrite existing output(s): {existing}")
    config.emc_dir.mkdir(parents=True, exist_ok=True)
    binned_output.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(source, "r") as handle:
        data = handle[DATA_PATH]
        if data.ndim != 4 or tuple(data.shape[1:]) != (N_MODULES, *MODULE_SHAPE):
            raise ValueError(
                f"Unexpected detector shape {data.shape}; expected (frames, 16, 512, 128)"
            )
        hit_indices = hit_indices_from_vds(handle)
    if len(hit_indices):
        allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
        requested = config.save_hits_workers if workers is None else workers
        actual_workers = min(requested, allocated)
        _parallel_convert(
            source,
            hit_indices,
            config.adu_per_photon,
            output,
            binned_output,
            actual_workers,
        )
    else:
        full = emcfile.PatternsSOneCollector()
        bin4 = emcfile.PatternsSOneCollector()
        _write_collector_atomic(full, output, N_MODULES * np.prod(MODULE_SHAPE))
        _write_collector_atomic(bin4, binned_output, np.prod(MODULE_SHAPE))
    print(f"Exported {len(hit_indices)} REDU hitFlag frames for run {run}")
    return output, binned_output, len(hit_indices)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int, help="run number")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--force", action="store_true", help="replace existing EMC outputs"
    )
    parser.add_argument(
        "-j", "--workers", type=int, help="parallel VDS reader processes"
    )
    args = parser.parse_args()
    export_run(
        load_config(args.config),
        args.run,
        args.force,
        args.workers,
    )


if __name__ == "__main__":
    main()
