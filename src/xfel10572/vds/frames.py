"""Build a Parquet metadata table for each VDS CXI file.

Adapted from beamtime 10482's ``build_vds_meta.py``. Proposal paths are read
from :class:`PipelineConfig`, making this implementation reusable.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import polars as pl

from .config import DEFAULT_CONFIG, PipelineConfig, load_config
from .runs import run_number_from_path
from .pump_laser import (
    PUMP_LASER_ON_PATH,
    LaserScheme,
    read_run_schemes,
    states_for_pulses,
)

IS_HIT_PATH = "entry_1/instrument_1/is_hit"
TRAIN_ID_PATH = "entry_1/trainId"
PULSE_ID_PATH = "entry_1/pulseId"
PULSE_ENERGY_PATH = "entry_1/instrument_1/pulse_energy_uJ"
LITPIXELS_PATH = "entry_1/instrument_1/litpixels"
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
    "is_hit": pl.Boolean,
    "event_litpixels": pl.Array(pl.UInt64, EVENT_MODULE_COUNT),
    "event_litpixel_modules": pl.Array(pl.Int64, EVENT_MODULE_COUNT),
    "run": pl.Int16,
    "emc_id": pl.Int64,
    "pump_laser_on": pl.Boolean,
    "pump_laser_scheme": pl.String,
}
BASE_COLUMNS = (
    "vds_id",
    "frame_id",
    "train_id",
    "pulse_id",
    "pulse_energy_uJ",
    "litpixels",
    "is_hit",
    "run",
    "emc_id",
    "pump_laser_on",
    "pump_laser_scheme",
)


def find_cxi_files(vds_dir: Path) -> list[Path]:
    pattern = "r????_proc.cxi"
    files = sorted((vds_dir / "proc").glob(pattern))
    return files or sorted(vds_dir.glob(pattern))


def cxi_for_run(config: PipelineConfig, run: int) -> Path:
    name = f"r{run:04d}_proc.cxi"
    for path in find_cxi_files(config.vds_dir):
        if path.name == name:
            return path
    raise FileNotFoundError(f"Missing processed {name} under {config.vds_dir}")


def output_for_cxi(cxi_path: Path, output_dir: Path) -> Path:
    return output_dir / cxi_path.with_suffix(".parquet").name


def event_file_for_run(run: int, events_dir: Path) -> Path:
    return events_dir / f"r{run:04d}_proc_events.h5"


def build_emc_ids(is_hit: np.ndarray) -> np.ndarray:
    """Map hit frames to their ordered position in the corresponding EMC file."""
    is_hit = np.asarray(is_hit, dtype=np.bool_)
    nframes = len(is_hit)
    ids = np.full(nframes, -1, dtype=np.int64)
    ids[is_hit] = np.arange(np.count_nonzero(is_hit), dtype=np.int64)
    return ids


def build_table(
    cxi: h5py.File, run: int, scheme: LaserScheme | None = None
) -> pl.DataFrame:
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
        raise ValueError(
            f"{LITPIXELS_PATH} must have shape ({nframes}, 16), got {litpixels.shape}"
        )
    hit_flags = np.asarray(cxi[IS_HIT_PATH], dtype=np.uint8)
    if hit_flags.shape != (nframes,):
        raise ValueError(
            f"{IS_HIT_PATH} must have shape ({nframes},), got {hit_flags.shape}"
        )
    if not np.all((hit_flags == 0) | (hit_flags == 1)):
        raise ValueError(f"{IS_HIT_PATH} contains values other than 0 and 1")
    is_hit = hit_flags.astype(np.bool_)
    if PUMP_LASER_ON_PATH in cxi:
        pump_states = np.asarray(cxi[PUMP_LASER_ON_PATH], dtype=np.int8)
        stored_scheme = str(cxi[PUMP_LASER_ON_PATH].attrs["laser_scheme"])
        scheme_name = None if stored_scheme == "UNKNOWN" else stored_scheme
    elif scheme is not None:
        pump_states = states_for_pulses(pulse_id, scheme)
        scheme_name = scheme.name
    else:
        pump_states = np.full(nframes, -1, dtype=np.int8)
        scheme_name = None
    if pump_states.shape != (nframes,) or not np.all(np.isin(pump_states, (-1, 0, 1))):
        raise ValueError(f"Invalid pump-laser states for run {run}")
    pump_values = [None if state < 0 else bool(state) for state in pump_states]
    df = pl.DataFrame(
        {
            "vds_id": pl.Series(np.arange(nframes), dtype=pl.UInt64),
            "frame_id": pl.Series(frame_id, dtype=pl.UInt64),
            "train_id": pl.Series(train_id, dtype=pl.UInt64),
            "pulse_id": pl.Series(pulse_id, dtype=pl.UInt64),
            "pulse_energy_uJ": pl.Series(pulse_energy, dtype=pl.Float64),
            "litpixels": pl.Series(litpixels, dtype=pl.Array(pl.Int32, 16)),
            "is_hit": pl.Series(is_hit, dtype=pl.Boolean),
            "run": pl.Series(np.full(nframes, run, dtype=np.int16), dtype=pl.Int16),
            "emc_id": pl.Series(build_emc_ids(is_hit), dtype=pl.Int64),
            "pump_laser_on": pl.Series(pump_values, dtype=pl.Boolean),
            "pump_laser_scheme": pl.Series(
                [scheme_name] * nframes, dtype=pl.String
            ),
        }
    )
    return df.with_columns(
        pl.when(pl.col("emc_id") < 0)
        .then(None)
        .otherwise(pl.col("emc_id"))
        .cast(pl.Int64)
        .alias("emc_id")
    ).select(BASE_COLUMNS)


def add_event_litpixels(
    df: pl.DataFrame, cxi: h5py.File, event_path: Path
) -> pl.DataFrame:
    nframes = df.height
    if not event_path.exists():
        return df.with_columns(
            pl.Series(
                "event_litpixels", [None] * nframes, dtype=SCHEMA["event_litpixels"]
            ),
            pl.Series(
                "event_litpixel_modules",
                [None] * nframes,
                dtype=SCHEMA["event_litpixel_modules"],
            ),
        )
    with h5py.File(event_path, "r") as events:
        event_train = np.asarray(events[TRAIN_ID_PATH], dtype=np.uint64)
        event_pulse = np.asarray(events[PULSE_ID_PATH], dtype=np.uint64)
        if not (
            np.array_equal(event_train, cxi[TRAIN_ID_PATH])
            and np.array_equal(event_pulse, cxi[PULSE_ID_PATH])
        ):
            raise ValueError(f"{event_path} frame IDs do not match VDS frame order")
        litpixels = np.asarray(events[EVENT_LITPIXELS_PATH], dtype=np.uint64)
        modules = np.asarray(events[EVENT_MODULES_PATH], dtype=np.int64)
    if litpixels.shape != (EVENT_MODULE_COUNT, nframes):
        raise ValueError(
            f"Invalid event litpixels shape in {event_path}: {litpixels.shape}"
        )
    if modules.shape != (EVENT_MODULE_COUNT,):
        raise ValueError(
            f"Invalid event modules shape in {event_path}: {modules.shape}"
        )
    return df.with_columns(
        pl.Series(
            "event_litpixels",
            np.ascontiguousarray(litpixels.T),
            dtype=SCHEMA["event_litpixels"],
        ),
        pl.Series(
            "event_litpixel_modules",
            np.tile(modules, (nframes, 1)),
            dtype=SCHEMA["event_litpixel_modules"],
        ),
    )


def write_one_meta(
    cxi_path: Path,
    output: Path,
    force: bool,
    events_dir: Path,
    run_database_file: Path | None = None,
) -> int | None:
    if output.exists() and not force:
        print(f"{output} exists; use --force to overwrite")
        return None
    output.parent.mkdir(parents=True, exist_ok=True)
    run = run_number_from_path(cxi_path)
    scheme = (
        read_run_schemes(run_database_file).get(run)
        if run_database_file is not None
        else None
    )
    with h5py.File(cxi_path, "r") as cxi:
        df = add_event_litpixels(
            build_table(cxi, run, scheme), cxi, event_file_for_run(run, events_dir)
        ).select(SCHEMA.keys())
    with NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        df.write_parquet(temporary, compression="zstd")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {df.height} rows to {output}")
    return df.height


def write_run(config: PipelineConfig, run: int, force: bool = False) -> int | None:
    cxi = cxi_for_run(config, run)
    return write_one_meta(
        cxi,
        output_for_cxi(cxi, config.metadata_dir),
        force,
        config.events_dir,
        config.run_database_path,
    )


def _write_args(args: tuple[Path, Path, bool, Path, Path | None]) -> int | None:
    return write_one_meta(*args)


def build_meta(
    config: PipelineConfig, runs: set[int] | None, force: bool, num_proc: int
) -> None:
    if num_proc < 1:
        raise ValueError("num_proc must be >= 1")
    files = find_cxi_files(config.vds_dir)
    if runs is not None:
        files = [path for path in files if run_number_from_path(path) in runs]
        missing = runs.difference(run_number_from_path(path) for path in files)
        if missing:
            raise FileNotFoundError(f"Missing processed CXIs for runs {sorted(missing)}")
    if not files:
        raise FileNotFoundError(f"No selected CXI files under {config.vds_dir}")
    tasks = [
        (
            p,
            output_for_cxi(p, config.metadata_dir),
            force,
            config.events_dir,
            config.run_database_path,
        )
        for p in files
    ]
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
    build_meta(
        load_config(args.config),
        set(args.runs) if args.runs else None,
        args.force,
        args.num_proc,
    )


if __name__ == "__main__":
    main()
