"""Load and align online REDU hit decisions with VDS frames."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

TRAIN_ID_PATH = "entry_1/trainId"
PULSE_ID_PATH = "entry_1/pulseId"
IS_HIT_PATH = "entry_1/instrument_1/is_hit"

REDU_BASE = "INSTRUMENT/SPB_DET_AGIPD1M-1/REDU/SPI_HITFINDER:output/data"
REDU_TRAIN_ID_PATH = f"{REDU_BASE}/trainId"
REDU_PULSE_ID_PATH = f"{REDU_BASE}/pulseId"
REDU_HIT_FLAG_PATH = f"{REDU_BASE}/hitFlag"


def redu_files(proposal_dir: Path, run: int) -> list[Path]:
    """Return the ordered REDU files for a processed run."""
    run_dir = proposal_dir / "proc" / f"r{run:04d}"
    files = sorted(run_dir.glob(f"CORR-R{run:04d}-REDU00-S*.h5"))
    if not files:
        raise FileNotFoundError(f"No REDU hit-finder files found under {run_dir}")
    return files


def _frame_ids(train_ids: np.ndarray, pulse_ids: np.ndarray) -> np.ndarray:
    """Pack a train/pulse pair into the frame identifier used by the pipeline."""
    train_ids = np.asarray(train_ids, dtype=np.uint64)
    pulse_ids = np.asarray(pulse_ids, dtype=np.uint64)
    if train_ids.shape != pulse_ids.shape or train_ids.ndim != 1:
        raise ValueError(
            f"trainId and pulseId must be equal-length vectors, got "
            f"{train_ids.shape} and {pulse_ids.shape}"
        )
    if pulse_ids.size and int(pulse_ids.max()) >= 2**12:
        raise ValueError("pulseId does not fit in the 12-bit frame-id field")
    return (train_ids << np.uint64(12)) | pulse_ids


def load_redu_hit_flags(files: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load train IDs, pulse IDs, and hit flags from one or more REDU chunks."""
    trains: list[np.ndarray] = []
    pulses: list[np.ndarray] = []
    flags: list[np.ndarray] = []
    for path in files:
        with h5py.File(path, "r") as source:
            train = np.asarray(source[REDU_TRAIN_ID_PATH], dtype=np.uint64)
            pulse = np.asarray(source[REDU_PULSE_ID_PATH], dtype=np.uint64)
            flag = np.asarray(source[REDU_HIT_FLAG_PATH], dtype=np.uint8)
        if train.shape != pulse.shape or train.shape != flag.shape or train.ndim != 1:
            raise ValueError(
                f"{path}: inconsistent REDU vector shapes: "
                f"trainId={train.shape}, pulseId={pulse.shape}, hitFlag={flag.shape}"
            )
        if not np.all((flag == 0) | (flag == 1)):
            raise ValueError(f"{path}: hitFlag contains values other than 0 and 1")
        trains.append(train)
        pulses.append(pulse)
        flags.append(flag)
    return tuple(np.concatenate(values) for values in (trains, pulses, flags))


def align_hit_flags(
    vds_train_ids: np.ndarray,
    vds_pulse_ids: np.ndarray,
    redu_train_ids: np.ndarray,
    redu_pulse_ids: np.ndarray,
    redu_flags: np.ndarray,
) -> np.ndarray:
    """Align REDU flags to VDS order and require a one-to-one frame match."""
    vds_ids = _frame_ids(vds_train_ids, vds_pulse_ids)
    redu_ids = _frame_ids(redu_train_ids, redu_pulse_ids)
    redu_flags = np.asarray(redu_flags, dtype=np.uint8)
    if redu_flags.shape != redu_ids.shape:
        raise ValueError(
            f"REDU hitFlag shape {redu_flags.shape} does not match IDs {redu_ids.shape}"
        )
    if np.array_equal(vds_ids, redu_ids):
        return redu_flags
    order = np.argsort(redu_ids)
    sorted_ids = redu_ids[order]
    if len(sorted_ids) > 1 and np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError("REDU contains duplicate (trainId, pulseId) frame identifiers")
    positions = np.searchsorted(sorted_ids, vds_ids)
    if np.any(positions == len(sorted_ids)) or not np.array_equal(
        sorted_ids[positions], vds_ids
    ):
        raise ValueError(
            "One or more VDS frames are absent from the REDU frame identifiers"
        )
    return redu_flags[order[positions]]


def add_hit_flags(vds_path: Path, proposal_dir: Path, run: int) -> int:
    """Add the aligned REDU ``is_hit`` dataset and return its hit count."""
    files = redu_files(proposal_dir, run)
    redu_train, redu_pulse, redu_flag = load_redu_hit_flags(files)
    with h5py.File(vds_path, "a") as target:
        if IS_HIT_PATH in target:
            raise FileExistsError(f"{vds_path}: {IS_HIT_PATH} already exists")
        flags = align_hit_flags(
            target[TRAIN_ID_PATH][...],
            target[PULSE_ID_PATH][...],
            redu_train,
            redu_pulse,
            redu_flag,
        )
        dataset = target.create_dataset(
            IS_HIT_PATH,
            data=flags,
            dtype=np.uint8,
            compression="gzip",
            shuffle=True,
        )
        dataset.attrs["source_dataset"] = REDU_HIT_FLAG_PATH
        dataset.attrs["source_files"] = np.asarray(
            [str(path) for path in files], dtype=h5py.string_dtype()
        )
    return int(flags.sum())
