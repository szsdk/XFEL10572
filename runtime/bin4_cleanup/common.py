"""Shared paths and inventory for the p010572 native bin4 cleanup."""

import hashlib
import os
from pathlib import Path

import emcfile as ef
import numpy as np
from scipy.spatial import cKDTree

from xfel10572.emc_source import BEAM, GEOMETRY, RESULTS, SAMPLES

OUT = Path(os.environ.get("XFEL_BIN4_RELEASE_DIR", "assets/results/bin4_cleanup/v1"))
if not OUT.resolve().is_relative_to(Path("assets/results/bin4_cleanup").resolve()):
    raise ValueError("Choose a version directory under assets/results/bin4_cleanup")
EXPANDED = RESULTS / "expanded-r40-400"
PRIOR = Path("assets/results/bp30_cleanup_cni143/v1/pixel_scores.parquet")
LABELS = {
    **SAMPLES,
    "polystyrene": "Polystyrene",
    "agbe": "Silver behenate",
    "agcube": "Silver nanocube",
}
KEYS = ["run", "emc_id", "frame_id"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(run):
    return BEAM / f"emc/bin4/r{run:04d}.emc"


def geometry():
    det = ef.detector(GEOMETRY)
    radius = np.linalg.norm(det.coor, axis=1)
    good = np.flatnonzero(det.mask == 0)
    distance, index = cKDTree(det.coor[good]).query(det.coor[good], k=9)
    neighbors = np.full((65536, 8), 65536, np.int32)
    neighbors[good] = np.where(distance[:, 1:] <= 6, good[index[:, 1:]], 65536)
    return det, radius, neighbors
