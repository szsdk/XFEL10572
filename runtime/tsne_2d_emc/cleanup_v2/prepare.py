"""Verify CNI-146's immutable inputs and prepare CNI-137-compatible run-ordered shards."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from xfel10572.emc_source import BEAM, RESULTS, SAMPLES

ROOT = RESULTS.resolve() / "cleanup-v2-r40-400"
RELEASE = RESULTS.resolve().parent / "bin4_cleanup/v2"
RELEASE_HASH = "20e0154447d07959faec3a846fa2f2f97348612115f686d3e518b1235b2454d9"
KEYS = ["run", "emc_id", "frame_id", "train_id", "pulse_id"]


def verify(item):
    path, expected = item
    with Path(path).open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Fingerprint mismatch for {path}")


def prepare():
    if (ROOT / "inputs.json").exists():
        raise FileExistsError("Verified workflow already exists")
    verify((RELEASE / "release.json", RELEASE_HASH))
    manifest = json.loads((RELEASE / "release.json").read_text())
    verify((manifest["v1_release"], manifest["v1_release_sha256"]))
    upstream = json.loads(Path(manifest["v1_release"]).read_text())["input_sha256"]
    artifacts = manifest["artifact_sha256"]
    digests = {RELEASE / "release.json": RELEASE_HASH}
    samples = sorted(p.name for p in (RELEASE / "datasets").iterdir())
    assert set(samples) == set(SAMPLES) | {"polystyrene", "agbe", "agcube"}
    for sample in samples:
        for rel in (
            f"datasets/{sample}/selection.parquet",
            f"datasets/{sample}/detector.h5",
            f"detectors/{sample}/detector.h5",
            f"detectors/{sample}/detector_bin1.h5",
        ):
            digests[RELEASE / rel] = artifacts[rel]
    for entry in manifest["indexes"].values():
        digests[Path(entry["path"])] = entry["sha256"]
    for name in (
        "coverage.parquet",
        "detectors/detectors.json",
        "radial_comparison.csv",
    ):
        digests[RELEASE / name] = artifacts[name]
    for item in digests.items():
        verify(item)
    coverage = pl.read_parquet(RELEASE / "coverage.parquet")
    assert coverage.height == coverage["frame_id"].n_unique() == 897891
    assert not coverage["rejected"].any()
    runs = coverage["run"].unique()
    assert len(runs) == 396
    for run in runs:
        for path in (
            BEAM / f"emc/bin4/r{run:04d}.emc",
            BEAM / f"vds/r{run:04d}_proc.parquet",
        ):
            digests[path] = upstream[str(path)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(verify, digests.items()))
    for entry in manifest["indexes"].values():
        index = pl.read_parquet(entry["path"])
        keys = [k for k in KEYS if k in index.columns]
        assert (
            index.height == coverage.height
            and coverage.join(index, on=keys, how="anti").is_empty()
        )
    ROOT.mkdir(exist_ok=True)
    stats = []
    for sample in samples:
        source = RELEASE / "datasets" / sample
        rows = pl.read_parquet(source / "selection.parquet").sort("run", "emc_id")
        assert rows.equals(
            coverage.filter(pl.col.cohort == sample)
            .sort("run", "emc_id")
            .select(rows.columns)
        )
        assert rows["cleanup_geometry_sha256"].unique().to_list() == [
            digests[source / "detector.h5"]
        ]
        assert (rows["photons_40_400"] - rows["removed_40_400"]).equals(
            rows["clean_photons_40_400"]
        )
        dest = ROOT / sample
        dest.mkdir(exist_ok=True)
        for name in ("selection.parquet", "detector.h5"):
            link = dest / name
            if link.is_symlink():
                assert link.resolve() == (source / name).resolve()
            else:
                link.symlink_to(source / name)
        if sample in SAMPLES:
            assert rows["clean_photons_40_400"].min() > 0
            old = RESULTS / "expanded-r40-400" / sample
            original = pl.read_parquet(old / "selection.parquet", columns=KEYS)
            assert original.equals(rows.select(KEYS))
            (dest / "chunks").mkdir(exist_ok=True)
            for i, ids in enumerate(np.array_split(rows["frame_id"].to_numpy(), 32)):
                path = Path("chunks") / f"chunk_{i:03d}.parquet"
                assert np.array_equal(ids, pl.read_parquet(old / path)["frame_id"])
                pl.DataFrame({"frame_id": ids}).write_parquet(dest / path)
        stats.append(
            rows.select(
                pl.col.cohort.first(),
                pl.len().alias("frames"),
                pl.col.run.n_unique().alias("runs"),
                pl.col.pulse_id.n_unique().alias("pulse_positions"),
                pl.col.worker_pixels.first(),
                pl.col.photons_40_400.sum(),
                pl.col.clean_photons_40_400.sum(),
                pl.col.isolated_clean.sum(),
                pl.col.isolated_raw.sum(),
            )
        )
    pl.concat(stats).write_csv(ROOT / "coverage.csv")
    (ROOT / "inputs.json").write_text(
        json.dumps({str(p): h for p, h in digests.items()}, indent=2)
    )


if __name__ == "__main__":
    prepare()
