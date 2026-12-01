"""Frame-keyed bin4 photon source for p010572 EMCClassify workers."""

import hashlib
from pathlib import Path

import emcfile as ef
import numpy as np
import polars as pl

BEAM = Path("/gpfs/exfel/u/scratch/SPB/202601/p010572")
GEOMETRY = BEAM / "geom/det_260626_v3_bin4.h5"
RESULTS = Path("assets/results/tsne_2d_emc")
SAMPLES = {
    "bp20": "Au bipyramids 20-70",
    "bp30": "Au bipyramids 30-100",
    "rods": "Au-Pd core-shell nanorods",
    "spheres": "Au spheres",
}


def check_geometry_digest(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Geometry fingerprint mismatch for {path}")


def dataset_geometry(folder, digest, detector_path=None):
    if digest is None:
        return GEOMETRY if detector_path is None else Path(detector_path)
    sibling = Path(folder) / "detector.h5"
    check_geometry_digest(sibling, digest)
    if detector_path is None:
        return sibling
    path = Path(detector_path)
    check_geometry_digest(path, digest)
    return path


class PatternSource:
    def __init__(
        self, selection, radius=None, minimum_radius=None, *, detector_path=None
    ):
        from spb_pipeline.db import EMCDatabase

        index = pl.read_parquet(selection, columns=["run", "emc_id", "frame_id"])
        if (
            index["frame_id"].null_count()
            or index["frame_id"].n_unique() != index.height
        ):
            raise ValueError("Null or ambiguous canonical frame ID")
        # Use the entire run index for file offsets, including excluded rows.
        full = pl.read_parquet(BEAM / "emc/db.parquet").join(
            index.select("run").unique(), on="run", how="semi"
        )
        keys = ["run", "emc_id", "frame_id"]
        unique_local = full.select(pl.struct("run", "emc_id").n_unique()).item()
        if full["frame_id"].n_unique() != full.height or unique_local != full.height:
            raise ValueError("Ambiguous frame or run-local EMC identity")
        if index.join(full, on=keys, how="anti").height:
            raise ValueError("Frame selection does not match the EMC index")
        self.allowed = index.select("frame_id")
        self.db = EMCDatabase(BEAM / "emc/bin4", 65536, full)
        digest = None
        if "cleanup_geometry_sha256" in pl.read_parquet_schema(selection):
            digests = (
                pl.read_parquet(selection, columns=["cleanup_geometry_sha256"])
                .to_series()
                .unique()
            )
            if len(digests) != 1 or digests[0] is None:
                raise ValueError("Missing or inconsistent cleanup geometry fingerprint")
            digest = digests[0]
            if radius not in (None, 400) or minimum_radius not in (None, 40):
                raise ValueError("The cleaned bp30 dataset uses native radii 40–400")
            minimum_radius, radius = 40, 400
        else:
            minimum_radius = 0 if minimum_radius is None else minimum_radius
            radius = 350 if radius is None else radius
        det = ef.detector(
            dataset_geometry(Path(selection).parent, digest, detector_path)
        )
        if det.mask.shape != (65536,):
            raise ValueError("Expected the full native bin4 detector")
        native_radius = np.linalg.norm(det.coor, axis=1)
        self.pixels = (
            (det.mask == 0)
            & (native_radius >= minimum_radius)
            & (native_radius <= radius)
        )
        self.det = ef.project_detector_to_2d(det[self.pixels], pixel_space="real")
        projected = ef.project_detector_to_2d(self.det)
        if not ef.detectors_allclose(self.det, projected):
            raise ValueError("Worker projection changes the real-pixel detector")

    def __call__(self, path):
        return self.read(pl.read_parquet(path, columns=["frame_id"]))

    def read(self, ids):
        values = ids["frame_id"]
        if values.n_unique() != ids.height or values.null_count():
            raise ValueError("Duplicate or null requested frame ID")
        if ids.join(self.allowed, on="frame_id", how="anti").height:
            raise KeyError("Frame outside the selection")
        photons = self.db.query(ids)[:, self.pixels]
        if photons.shape != (ids.height, int(self.pixels.sum())):
            raise ValueError("Unexpected photon array dimensions")
        return photons, self.det[:], values.to_numpy()
