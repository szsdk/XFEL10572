"""Detector transformations used by reconstruction stages."""

from __future__ import annotations

from pathlib import Path

import emcfile
import numpy as np

FULL_SHAPE = (16, 512, 128)
BIN4_SHAPE = (16, 128, 32)


def make_bin4_detector(source: Path, destination: Path, force: bool = False) -> Path:
    """Create geometry matching ``(16, 512, 128)`` frames binned 4x4."""
    source = Path(source)
    destination = Path(destination)
    if destination.exists() and not force:
        detector = emcfile.detector(destination)
        if detector.num_pix != int(np.prod(BIN4_SHAPE)):
            raise ValueError(f"Existing bin4 detector has {detector.num_pix} pixels")
        return destination

    detector = emcfile.detector(source)
    if detector.num_pix != int(np.prod(FULL_SHAPE)):
        raise ValueError(f"Expected {np.prod(FULL_SHAPE)} detector pixels")
    grouped_shape = (16, 128, 4, 32, 4)
    coor = detector.coor.reshape(*grouped_shape, 3).mean(axis=(2, 4))
    factor = detector.factor.reshape(grouped_shape).sum(axis=(2, 4))
    original_mask = detector.mask.reshape(grouped_shape)
    mask = np.where(np.all(original_mask == 0, axis=(2, 4)), 0, 2).astype(np.int32)
    binned = emcfile.Detector(
        coor.reshape(-1, 3),
        factor.ravel(),
        mask.ravel(),
        detector.detd,
        detector.ewald_rad,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".tmp" + destination.suffix)
    temporary.unlink(missing_ok=True)
    binned.write(temporary)
    temporary.replace(destination)
    return destination
