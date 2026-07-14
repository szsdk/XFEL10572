"""Build a Parquet metadata table for each VDS CXI file.

Adapted from beamtime 10482's ``build_vds_meta.py``. Proposal paths are read
from :class:`PipelineConfig`, making this implementation reusable.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re

import h5py
import numpy as np
import polars as pl

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config

TRAIN_ID_PATH = "entry_1/trainId"
PULSE_ID_PATH = "entry_1/pulseId"
PULSE_ENERGY_PATH = "entry_1/instrument_1/pulse_energy_uJ"
LITPIXELS_PATH = "entry_1/instrument_1/litpixels"
HIT_INDICES_PATH = "entry_1/instrument_1/hit_indices"
EVENT_LITPIXELS_PATH = "entry_1/litpixels"
EVENT_MODULES_PATH = "entry_1/modules"
EVENT_MODULE_COUNT = 4

SCHEMA = {
    "vds_id": pl.UInt64,
    "frame_id": pl.UInt64,
    "train_id": pl.UInt64,
    "pulse_id": pl.UInt64,
    "pulse_energy_uJ": pl.Float64,
    "litpixels": pl.Array(pl.Int32, 16),
    "event_litpixels": pl.Array(pl.UInt64, EVENT_MODULE_COUNT),
    "event_litpixel_modules": pl.Array(pl.Int64, EVENT_MODULE_COUNT),
    "run": pl.Int16,
    "emc_id": pl.Int64,
}
BASE_COLUMNS = (
    "vds_id", "frame_id", "train_id", "pulse_id", "pulse_energy_uJ",
    "litpixels", "run", "emc_id",
)


def parse_run(path: Path) -> int:
    match = re.search(r"r(\d{4})", path.name)
    if match is None:
        raise ValueError(f"Could not parse run number from {path}")
    return int(match.group(1))


def find_cxi_files(vds_dir: Path) -> list[Path]:
    files = sorted((vds_dir / "proc").glob("*.cxi"))
    return files or sorted(vds_dir.glob("*.cxi"))


def cxi_for_run(config: PipelineConfig, run: int) -> Path:
    matches = sorted((config.vds_dir / "proc").glob(f"r{run:04d}*.cxi"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one CXI for run {run}, found {len(matches)} under {config.vds_dir / 'proc'}"
        )
    return matches[0]


def output_for_cxi(cxi_path: Path, output_dir: Path) -> Path:
    return output_dir / cxi_path.with_suffix(".parquet").name


def event_file_for_run(run: int, events_dir: Path) -> Path:
    return events_dir / f"r{run:04d}_proc_events.h5"


def build_emc_ids(hit_indices: np.ndarray | None, nframes: int) -> np.ndarray:
    ids = np.full(nframes, -1, dtype=np.int64)
    if hit_indices is not None:
        ids[hit_indices] = np.arange(len(hit_indices), dtype=np.int64)
    return ids


def build_table(cxi: h5py.File, run: int) -> pl.DataFrame:
    train_id = np.asarray(cxi[TRAIN_ID_PATH], dtype=np.uint64)
    pulse_id = np.asarray(cxi[PULSE_ID_PATH], dtype=np.uint64)
    nframes = len(train_id)
    frame_id = (train_id << np.uint64(12)) + pulse_id
    pulse_energy = (
        np.asarray(cxi[PULSE_ENERGY_PATH], dtype=np.float64)
        if PULSE_ENERGY_PATH in cxi
        else np.full(nframes, np.nan, dtype=np.float64)
    )
    litpixels = np.asarray(cxi[LITPIXELS_PATH], dtype=np.int32)
    if litpixels.shape != (nframes, 16):
        raise ValueError(f"{LITPIXELS_PATH} must have shape ({nframes}, 16), got {litpixels.shape}")
    hit_indices = (
        np.asarray(cxi[HIT_INDICES_PATH], dtype=np.int64)
        if HIT_INDICES_PATH in cxi else None
    )
    df = pl.DataFrame({
        "vds_id": pl.Series(np.arange(nframes), dtype=pl.UInt64),
        "frame_id": pl.Series(frame_id, dtype=pl.UInt64),
        "train_id": pl.Series(train_id, dtype=pl.UInt64),
        "pulse_id": pl.Series(pulse_id, dtype=pl.UInt64),
        "pulse_energy_uJ": pl.Series(pulse_energy, dtype=pl.Float64),
        "litpixels": pl.Series(litpixels, dtype=pl.Array(pl.Int32, 16)),
        "run": pl.Series(np.full(nframes, run, dtype=np.int16), dtype=pl.Int16),
        "emc_id": pl.Series(build_emc_ids(hit_indices, nframes), dtype=pl.Int64),
    })
    return df.with_columns(
        pl.when(pl.col("emc_id") < 0).then(None).otherwise(pl.col("emc_id"))
        .cast(pl.Int64).alias("emc_id")
    ).select(BASE_COLUMNS)


def add_event_litpixels(df: pl.DataFrame, cxi: h5py.File, event_path: Path) -> pl.DataFrame:
    nframes = df.height
    if not event_path.exists():
        return df.with_columns(
            pl.Series("event_litpixels", [None] * nframes, dtype=SCHEMA["event_litpixels"]),
            pl.Series("event_litpixel_modules", [None] * nframes, dtype=SCHEMA["event_litpixel_modules"]),
        )
    with h5py.File(event_path, "r") as events:
        event_train = np.asarray(events[TRAIN_ID_PATH], dtype=np.uint64)
        event_pulse = np.asarray(events[PULSE_ID_PATH], dtype=np.uint64)
        if not (np.array_equal(event_train, cxi[TRAIN_ID_PATH]) and np.array_equal(event_pulse, cxi[PULSE_ID_PATH])):
            raise ValueError(f"{event_path} frame IDs do not match VDS frame order")
        litpixels = np.asarray(events[EVENT_LITPIXELS_PATH], dtype=np.uint64)
        modules = np.asarray(events[EVENT_MODULES_PATH], dtype=np.int64)
    if litpixels.shape != (EVENT_MODULE_COUNT, nframes):
        raise ValueError(f"Invalid event litpixels shape in {event_path}: {litpixels.shape}")
    if modules.shape != (EVENT_MODULE_COUNT,):
        raise ValueError(f"Invalid event modules shape in {event_path}: {modules.shape}")
    return df.with_columns(
        pl.Series("event_litpixels", np.ascontiguousarray(litpixels.T), dtype=SCHEMA["event_litpixels"]),
        pl.Series("event_litpixel_modules", np.tile(modules, (nframes, 1)), dtype=SCHEMA["event_litpixel_modules"]),
    )


def write_one_meta(cxi_path: Path, output: Path, force: bool, events_dir: Path) -> int | None:
    if output.exists() and not force:
        print(f"{output} exists; use --force to overwrite")
        return None
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    run = parse_run(cxi_path)
    with h5py.File(cxi_path, "r") as cxi:
        df = add_event_litpixels(
            build_table(cxi, run), cxi, event_file_for_run(run, events_dir)
        ).select(SCHEMA.keys())
    df.write_parquet(temporary, compression="zstd")
    temporary.replace(output)
    print(f"Wrote {df.height} rows to {output}")
    return df.height


def write_run(config: PipelineConfig, run: int, force: bool = False) -> int | None:
    cxi = cxi_for_run(config, run)
    return write_one_meta(cxi, output_for_cxi(cxi, config.metadata_dir), force, config.events_dir)


def _write_args(args: tuple[Path, Path, bool, Path]) -> int | None:
    return write_one_meta(*args)


def build_meta(config: PipelineConfig, runs: set[int] | None, force: bool, num_proc: int) -> None:
    if num_proc < 1:
        raise ValueError("num_proc must be >= 1")
    files = find_cxi_files(config.vds_dir)
    if runs is not None:
        files = [path for path in files if parse_run(path) in runs]
    if not files:
        raise FileNotFoundError(f"No selected CXI files under {config.vds_dir}")
    tasks = [(p, output_for_cxi(p, config.metadata_dir), force, config.events_dir) for p in files]
    workers = min(num_proc, len(tasks))
    if workers == 1:
        for task in tasks:
            _write_args(task)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_write_args, tasks, chunksize=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--runs", type=int, nargs="+")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--num-proc", type=int, default=1)
    args = parser.parse_args()
    build_meta(load_config(args.config), set(args.runs) if args.runs else None, args.force, args.num_proc)


if __name__ == "__main__":
    main()
