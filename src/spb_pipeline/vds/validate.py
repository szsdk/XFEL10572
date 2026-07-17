"""Validate viewer-facing CXI datasets and detector compatibility."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from spb_pipeline.config import DEFAULT_CONFIG, load_config
from .hit_flags import IS_HIT_PATH
from .pump_laser import PUMP_LASER_ON_PATH

REQUIRED = {
    "entry_1/instrument_1/detector_1/data": 4,
    "entry_1/instrument_1/litpixels": 2,
    IS_HIT_PATH: 1,
    "entry_1/trainId": 1,
    "entry_1/pulseId": 1,
    PUMP_LASER_ON_PATH: 1,
}


def validate(cxi_path: Path, detector_path: Path, read_frame: bool = True) -> None:
    with h5py.File(cxi_path, "r") as cxi:
        datasets = {}
        for name, ndim in REQUIRED.items():
            dataset = cxi[name]
            if dataset.ndim != ndim:
                raise ValueError(
                    f"{name}: expected {ndim} dimensions, got {dataset.shape}"
                )
            datasets[name] = dataset
        data = datasets["entry_1/instrument_1/detector_1/data"]
        frame_count = data.shape[0]
        if data.shape[1:] != (16, 512, 128):
            raise ValueError(f"Unexpected AGIPD data shape: {data.shape}")
        for name, dataset in datasets.items():
            if dataset.shape[0] != frame_count:
                raise ValueError(
                    f"Frame-count mismatch for {name}: {dataset.shape[0]} != {frame_count}"
                )
        if datasets["entry_1/instrument_1/litpixels"].shape[1] != 16:
            raise ValueError("Litpixel data does not contain 16 modules")
        flags = np.asarray(datasets[IS_HIT_PATH], dtype=np.uint8)
        if not np.all((flags == 0) | (flags == 1)):
            raise ValueError(f"{IS_HIT_PATH} contains values other than 0 and 1")
        pump_states = np.asarray(datasets[PUMP_LASER_ON_PATH], dtype=np.int8)
        if not np.all(np.isin(pump_states, (-1, 0, 1))):
            raise ValueError(
                f"{PUMP_LASER_ON_PATH} contains values other than -1, 0 and 1"
            )
        if read_frame and frame_count:
            frame = np.asarray(data[0])
            if frame.shape != (16, 512, 128):
                raise ValueError(f"Could not read a complete frame: {frame.shape}")
    with h5py.File(detector_path, "r") as detector:
        pixel_count = int(np.asarray(detector["qx"]).size)
        if pixel_count != 16 * 512 * 128:
            raise ValueError(f"Detector has {pixel_count} pixels, expected 1048576")
        for name in ("qx", "qy", "qz", "mask"):
            if name not in detector:
                raise KeyError(f"Detector dataset missing: {name}")
    print(
        f"OK: {cxi_path}: {frame_count} readable frames, "
        f"{int(flags.sum())} REDU hits; detector pixels={pixel_count}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cxi", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--detector", type=Path, help="Override detector from configuration"
    )
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    validate(args.cxi, args.detector or config.detector_file, not args.metadata_only)


if __name__ == "__main__":
    main()
