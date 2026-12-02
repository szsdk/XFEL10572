"""Load measured bp30 photons from the frozen PR-assisted 3D input release."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import emcfile as ef
import numpy as np
import polars as pl

DEFAULT_RELEASE = Path("assets/results/pr_assisted_3d/rebuild-v1/inputs")
SCHEMA_VERSION = 1
FRAME_KEYS = ("run", "emc_id", "frame_id")
PIXEL_COUNTS = {1: 1_048_576, 4: 65_536}
DETECTOR_FILES = {1: "detector_bin1.h5", 4: "detector.h5"}
PARTITION_FILES = {
    ("evaluation", None): "evaluation.parquet",
    ("discovery", "A"): "discovery_a.parquet",
    ("discovery", "B"): "discovery_b.parquet",
    ("reconstruction", "A"): "reconstruction_a.parquet",
    ("reconstruction", "B"): "reconstruction_b.parquet",
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sha256(path: Path, expected: str) -> Path:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 {actual} differs from frozen {expected}")
    return path


def detector_support(detector, radius=(40.0, 400.0)) -> np.ndarray:
    """Return original detector columns on the selected good-pixel support."""
    if radius is None:
        return detector.mask == 0
    inner, outer = radius
    if not (np.isfinite(inner) and np.isfinite(outer) and 0 <= inner <= outer):
        raise ValueError("Radius must be a finite increasing interval in native pixels")
    norms = np.linalg.norm(detector.coor, axis=1)
    return (detector.mask == 0) & (norms >= inner) & (norms <= outer)


class InputRelease:
    """Read verified release products and open an explicit measurement partition."""

    def __init__(self, path: Path = DEFAULT_RELEASE):
        self.path = Path(path).resolve(strict=True)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        if self.manifest["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Unsupported measurement manifest schema")

    def artifact(self, name: str) -> Path:
        return verify_sha256(self.path / name, self.manifest["artifacts"][name])

    def measurement_file(self, run: int, binning: int) -> Path:
        record = self.manifest["runs"][str(run)][f"bin{binning}"]
        return verify_sha256(Path(record["path"]), record["sha256"])

    def frames(self, partition: str, stream: str | None = None) -> pl.DataFrame:
        try:
            filename = PARTITION_FILES[partition, stream]
        except KeyError:
            raise ValueError(
                "Pass discovery or reconstruction with A/B, or evaluation alone"
            ) from None
        return pl.read_parquet(self.artifact(filename))

    def open(
        self,
        partition: str,
        stream: str | None = None,
        *,
        binning: int = 4,
        radius: tuple[float, float] | None = (40.0, 400.0),
    ) -> MeasurementSource:
        """Open one partition with true 3D geometry in original pixel order."""
        return MeasurementSource(self, self.frames(partition, stream), binning, radius)


class MeasurementSource:
    """PatternSource-compatible reads using the maintained run-local EMC reader.

    Counts are sparse, unscaled integers. Detector factors retain their stored
    summed exposure convention. Project to 2D only for algorithms requiring it.
    """

    def __init__(self, release, frames, binning, radius):
        from spb_pipeline.db import EMCDatabase

        if binning not in PIXEL_COUNTS:
            raise ValueError("Binning must be 1 or 4")
        self.frames = frames
        self._release = release
        self._binning = binning
        self._verified_runs: set[int] = set()
        self._keys = frames.select("frame_id", "run")
        full = pl.read_parquet(
            release.artifact("source_index.parquet"), columns=FRAME_KEYS
        )
        full = full.join(frames.select("run").unique(), on="run", how="semi")
        if frames.join(full, on=FRAME_KEYS, how="anti").height:
            raise ValueError("Partition does not match the frozen source index")
        base = Path(release.manifest["measurement_directories"][f"bin{binning}"])
        self._db = EMCDatabase(base, PIXEL_COUNTS[binning], full)
        det = ef.detector(release.artifact(DETECTOR_FILES[binning]), normalize=False)
        self.pixels = detector_support(det, radius)
        self.pixels.setflags(write=False)
        if det.num_pix != PIXEL_COUNTS[binning] or not self.pixels.any():
            raise ValueError("Unexpected detector size or empty measured support")
        self.detector = det[self.pixels]

    def read(self, ids: pl.DataFrame):
        """Return (sparse counts, 3D detector, ordered canonical IDs)."""
        keys = ids.select("frame_id")
        if (
            keys.is_empty()
            or keys["frame_id"].null_count()
            or keys.unique().height != keys.height
        ):
            raise ValueError(
                "Requested frame IDs must be nonempty, non-null and unique"
            )
        if not keys.schema["frame_id"].is_integer():
            raise ValueError("Requested frame IDs must be integers")
        keys = keys.cast({"frame_id": pl.UInt64})
        requested = keys.join(self._keys, on="frame_id", how="left")
        if requested["run"].null_count():
            raise KeyError("Frame outside the explicitly opened partition")
        for run in sorted(set(requested["run"]) - self._verified_runs):
            path = self._release.measurement_file(run, self._binning)
            if path != self._db.base_dir / f"r{run:04d}.emc":
                raise ValueError(
                    "Measurement path differs from the frozen EMC directory"
                )
            self._verified_runs.add(run)
        counts = self._db.query(keys)[:, self.pixels]
        if counts.shape != (keys.height, self.detector.num_pix):
            raise ValueError("Unexpected photon array dimensions")
        return counts, self.detector[:], keys["frame_id"].to_numpy()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    parser.add_argument(
        "--partition", choices=["discovery", "reconstruction"], required=True
    )
    parser.add_argument("--stream", choices=["A", "B"], required=True)
    parser.add_argument("--binning", choices=[1, 4], type=int, default=4)
    args = parser.parse_args()
    source = InputRelease(args.release).open(
        args.partition, args.stream, binning=args.binning
    )
    sample = source.frames.group_by("run").first().sort("run", descending=True).head(3)
    counts, detector, frame_ids = source.read(sample)
    print(
        json.dumps(
            {
                "partition": args.partition,
                "stream": args.stream,
                "available_frames": source.frames.height,
                "binning": args.binning,
                "supported_pixels": detector.num_pix,
                "supported_exposure_sum": float(detector.factor.sum()),
                "frame_ids": frame_ids.tolist(),
                "counts_on_support": counts.sum(axis=1).tolist(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
