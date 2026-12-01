"""Reconcile the static release with the beamtime and CNI-147 indexes and GPU checks."""

import json
import shutil
import subprocess
from pathlib import Path

import polars as pl
from common import BEAM, KEYS, LABELS, OUT, sha
from union import V1, V1_MANIFEST_SHA, require_union_output


def seal_union():
    require_union_output()
    rows = pl.read_parquet(OUT / "coverage.parquet")
    assert (
        rows.height
        == rows["frame_id"].n_unique()
        == rows.unique(["run", "emc_id"]).height
    )
    checks = pl.read_parquet(OUT / "validation/worker*.parquet")
    assert checks["loglikeli"].is_finite().all()
    pairs = json.loads((OUT / "detectors/detectors.json").read_text())
    assert set(pairs) == set(rows["cohort"]) == set(LABELS) == set(checks["scope"])
    for name, pair in pairs.items():
        folder = OUT / "datasets" / name
        kept = pl.read_parquet(folder / "selection.parquet")
        rejected = pl.read_parquet(folder / "rejected.parquet")
        g = rows.filter(pl.col.cohort == name)
        assert kept.height + rejected.height == g.height
        assert (
            kept["frame_id"].n_unique() == kept.height
            and rejected["frame_id"].n_unique() == rejected.height
        )
        assert g.filter(~pl.col.rejected).join(kept, on=KEYS, how="anti").is_empty()
        assert g.filter(pl.col.rejected).join(rejected, on=KEYS, how="anti").is_empty()
        assert kept["sample"].unique().to_list() == [LABELS[name]]
        assert kept["scope"].unique().to_list() == [name]
        assert (
            kept["cleanup_geometry_sha256"].unique().to_list()
            == [sha(folder / "detector.h5")]
            == [pair["bin4_sha256"]]
        )
        assert (
            kept["cleanup_bin1_sha256"].unique().to_list()
            == [sha(OUT / "detectors" / name / "detector_bin1.h5")]
            == [pair["native_sha256"]]
        )
        probe = checks.filter(pl.col.scope == name)
        assert probe.join(kept, on=KEYS, how="anti").is_empty()
        for c in ["run", "pulse_id", "pump_laser_on"]:
            assert set(probe[c]) == set(kept[c])
    resolution = Path("assets/results/run_resolution/v1")
    index_paths = {
        "beamtime": BEAM / "emc/db.parquet",
        "CNI-147": resolution / "db.parquet",
    }
    index_checks = {}
    outside = []
    for label, path in index_paths.items():
        index = pl.read_parquet(path, columns=KEYS)
        assert (
            index.height
            == index["frame_id"].n_unique()
            == index.unique(["run", "emc_id"]).height
        )
        assert rows.join(index, on=KEYS, how="anti").is_empty()
        extra = index.join(rows, on=KEYS, how="anti")
        outside.append(extra.with_columns(pl.lit(label).alias("index")))
        index_checks[label] = {
            "path": str(path.resolve()),
            "sha256": sha(path),
            "frames": index.height,
            "runs": index["run"].n_unique(),
            "outside_v2": extra.height,
        }
    pl.concat(outside).write_parquet(OUT / "outside_coverage.parquet")
    r147 = pl.read_csv(resolution / "runs.csv")
    inv = pl.read_csv(V1 / "runs.csv").join(
        r147.select("run", "status", "reason", "raw_stored_frames", "hit_selected"),
        on="run",
        how="left",
        validate="1:1",
    )
    assert inv.filter(pl.col.indexed == 0).height == r147.height
    inv.write_csv(OUT / "runs.csv")
    assert sha(V1 / "release.json") == V1_MANIFEST_SHA
    source_seal = json.loads((V1 / "release.json").read_text())
    shutil.copyfile(Path(__file__).with_name("UNIONS.md"), OUT / "README.md")
    release = {
        "issue": "CNI-146",
        "version": "sample unions",
        "code_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "v1_release": str((V1 / "release.json").resolve()),
        "v1_release_sha256": V1_MANIFEST_SHA,
        "source_native_sha256": source_seal["source_native_sha256"],
        "source_bin4_sha256": source_seal["source_bin4_sha256"],
        "pipeline_revision": source_seal["pipeline_revision"],
        "indexes": index_checks,
        "CNI-147_resolution_sha256": sha(resolution / "validation.json"),
        "indexed_coverage": rows.height,
        "retained": rows.filter(~pl.col.rejected).height,
        "rejected": int(rows["rejected"].sum()),
        "scored_probes": checks.height,
        "scopes": len(pairs),
        "artifact_sha256": {
            str(p.relative_to(OUT)): sha(p)
            for p in sorted(OUT.rglob("*"))
            if p.is_file() and p.suffix != ".log" and p.name != "release.json"
        },
    }
    (OUT / "release.json").write_text(json.dumps(release, indent=2) + "\n")


if __name__ == "__main__":
    seal_union()
