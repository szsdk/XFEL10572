"""Reconcile deliverables, lock source fingerprints and record the validated release."""

import csv
import inspect
import json
import shutil
import subprocess
from pathlib import Path

import emcfile as ef
import polars as pl
from common import BEAM, GEOMETRY, KEYS, OUT, sha
from native import NATIVE
from spb_pipeline.reconstruction import detector as binning


def seal():
    index = pl.read_parquet(BEAM / "emc/db.parquet")
    coverage = pl.read_parquet(OUT / "coverage.parquet")
    inv = pl.read_csv(OUT / "runs.csv")
    with (BEAM / "szsdk/env/assets/run_info.csv").open(encoding="utf-8-sig") as f:
        logged = {
            int(r[0]): r[2].strip()
            for r in csv.reader(f)
            if r and r[0].strip().isdigit()
        }
    assert logged == dict(inv.select("run", "sample").iter_rows())
    for r in inv.filter(pl.col.indexed == 0)["run"]:
        path = BEAM / f"emc/r{r:04d}.emc"
        if path.exists():
            assert ef.file_patterns(path).shape == (0, 1048576)
    assert coverage.height == coverage["frame_id"].n_unique() == index.height
    assert index.join(coverage, on=KEYS, how="anti").is_empty()
    checks = pl.read_parquet(OUT / "validation/worker*.parquet")
    fingerprint = json.loads((OUT / "detectors/detectors.json").read_text())
    assert set(checks["scope"]) == set(fingerprint) == set(coverage["scope"])
    selections = pl.read_parquet(
        OUT / "datasets/*/*/selection.parquet",
        columns=[*KEYS, "scope", "cleanup_geometry_sha256", "cleanup_bin1_sha256"],
    )
    rejected = pl.read_parquet(OUT / "datasets/*/rejected.parquet", columns=KEYS)
    assert selections.height + rejected.height == index.height
    assert selections["frame_id"].n_unique() == selections.height
    assert (
        coverage.filter(~pl.col.rejected)
        .join(selections, on=selections.columns, how="anti")
        .is_empty()
    )
    assert (
        coverage.filter(pl.col.rejected).join(rejected, on=KEYS, how="anti").is_empty()
    )
    for scope, meta in fingerprint.items():
        path = OUT / "detectors" / scope
        assert sha(path / "detector_bin1.h5") == meta["native_sha256"]
        assert sha(OUT / "datasets" / scope / "detector.h5") == meta["bin4_sha256"]
    sources = {}
    for fn in ("inputs.json", "native/inputs.json", "diagnostic_inputs.json"):
        sources.update(json.loads((OUT / fn).read_text()))
    for p, digest in sources.items():
        assert sha(Path(p)) == digest, p
    pipeline = Path(inspect.getfile(binning)).resolve().parents[3]
    for name in (
        "src/spb_pipeline/reconstruction/detector.py",
        "src/spb_pipeline/preprocessing/save_hits.py",
        "configs/p010572.toml",
    ):
        sources[str(pipeline / name)] = sha(pipeline / name)
    shutil.copyfile(Path(__file__).with_name("README.md"), OUT / "README.md")
    hashes = {
        str(p.relative_to(OUT)): sha(p)
        for p in sorted(OUT.rglob("*"))
        if p.is_file() and p.suffix != ".log" and p.name != "release.json"
    }
    release = {
        "issue": "CNI-146",
        "acquisition": "p010572",
        "code_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "pipeline_revision": subprocess.check_output(
            ["git", "-C", pipeline, "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_native_sha256": sha(NATIVE),
        "source_bin4_sha256": sha(GEOMETRY),
        "shared_geometry_sha256": sha(OUT / "detectors/native_geometry.h5"),
        "indexed_frames": index.height,
        "retained": selections.height,
        "rejected": rejected.height,
        "runs_with_measurements": index["run"].n_unique(),
        "metadata_runs": inv.height,
        "native_bin4_count_checked_frames": coverage.height,
        "validated_scopes": len(fingerprint),
        "scored_frames": checks.height,
        "likelihood_range": [checks["loglikeli"].min(), checks["loglikeli"].max()],
        "input_sha256": sources,
        "artifact_sha256": hashes,
    }
    (OUT / "release.json").write_text(json.dumps(release, indent=2))


if __name__ == "__main__":
    seal()
