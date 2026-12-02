"""Build the static sample unions from the sealed CNI-146 pulse-scoped evidence."""

import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import polars as pl
from common import BEAM, GEOMETRY, KEYS, LABELS, OUT, sha
from datasets import datasets
from native import NATIVE
from report import report
from spb_pipeline.reconstruction.detector import make_bin4_detector

from xfel10572.native_quality import contributors

V1 = Path("assets/results/bin4_cleanup/v1")
V1_MANIFEST_SHA = "5c2ce23461164865cd6d0ed9b4acd453c2ab17889e2382d66a92385b3f8c7acc"


def verify_evidence():
    assert sha(V1 / "release.json") == V1_MANIFEST_SHA
    seal = json.loads((V1 / "release.json").read_text())
    # Reuse the all-frame bin1/bin4 proof only for identical measurement files.
    for name, digest in seal["input_sha256"].items():
        if Path(name) != BEAM / "emc/db.parquet":
            assert sha(Path(name)) == digest, name
    for name, digest in seal["artifact_sha256"].items():
        if name.startswith(("profile/frames", "native/events")) or name in {
            "detectors/detectors.json",
            "native_candidates.parquet",
            "index.parquet",
            "coverage.parquet",
            "bin1_to_bin4.npy",
            "routes.csv",
            "runs.csv",
            "prior_leads.parquet",
            "cohorts.csv",
            "conditions.csv",
            "radial.csv",
        }:
            assert sha(V1 / name) == digest, name
    index = pl.read_parquet(V1 / "index.parquet")
    current = pl.read_parquet(BEAM / "emc/db.parquet")
    assert index.height == seal["native_bin4_count_checked_frames"]
    assert (
        current.height
        == current["frame_id"].n_unique()
        == current.unique(["run", "emc_id"]).height
    )
    assert index.join(current, on=KEYS, how="anti").is_empty()
    return index


def release_detectors(index):
    prior = json.loads((V1 / "detectors/detectors.json").read_text())
    confirmed = pl.read_parquet(V1 / "native_candidates.parquet").filter(
        pl.col.confirmed
    )
    routes = pl.read_csv(V1 / "routes.csv")
    assert set(index["cohort"]) == set(LABELS) == set(confirmed["cohort"])
    assert set(prior) == set(routes["scope"])
    mapping = contributors()
    np.testing.assert_array_equal(mapping, np.load(V1 / "bin1_to_bin4.npy"))
    with h5py.File(GEOMETRY) as h:
        coarse = {k: v[()] for k, v in h.items()}
    base = OUT / "detectors"
    base.mkdir()
    manifest = {}
    for name in sorted(LABELS):
        group = confirmed.filter(pl.col.cohort == name)
        subset = routes.filter(pl.col.cohort == name)
        pulses = set(index.filter(pl.col.cohort == name)["pulse_id"])
        assert pulses == set(subset["pulse_id"])
        assert set(group["pulse"]) <= pulses | {-1}
        scopes = sorted(set(subset["scope"]))
        native_ids = sorted(set(group["pixel"]))
        assert set(native_ids) == set().union(*(prior[s]["bin1_added"] for s in scopes))
        coarse_ids = sorted(
            set(mapping[native_ids]) & set(np.flatnonzero(coarse["mask"] == 0))
        )
        assert set(coarse_ids) == set().union(*(prior[s]["bin4_added"] for s in scopes))
        folder = base / name
        folder.mkdir()
        target = folder / "detector_bin1.h5"
        shutil.copyfile(NATIVE, target)
        with h5py.File(target, "r+") as h:
            assert np.all(h["mask"][:][native_ids] == 0)
            h["mask"][native_ids] = 2
        with h5py.File(target) as h, h5py.File(NATIVE) as orig:
            assert set(h) == set(orig)
            for k in h:
                expected = orig[k][()]
                if k == "mask":
                    expected[native_ids] = 2
                np.testing.assert_array_equal(h[k][()], expected)
        manifest[name] = {
            "bin1_added": native_ids,
            "bin4_added": list(map(int, coarse_ids)),
            "broad_native": sorted(set(group.filter(pl.col.pulse == -1)["pixel"])),
            "v1_scopes": scopes,
            "native_sha256": sha(target),
        }
    for name, entry in manifest.items():
        folder = base / name
        derived = make_bin4_detector(
            folder / "detector_bin1.h5", folder / "detector.h5"
        )
        mask = coarse["mask"].copy()
        mask[entry["bin4_added"]] = 2
        with h5py.File(derived) as h:
            assert set(h) == set(coarse)
            for k in h:
                np.testing.assert_array_equal(
                    h[k][()], mask if k == "mask" else coarse[k]
                )
        entry["bin4_sha256"] = sha(derived)
    (base / "detectors.json").write_text(json.dumps(manifest, indent=2) + "\n")
    confirmed.sort("cohort", "pixel", "pulse").write_parquet(
        OUT / "native_evidence.parquet"
    )


def require_union_output():
    if OUT.resolve().is_relative_to(V1.resolve()):
        raise ValueError("Set XFEL_BIN4_RELEASE_DIR to a new version directory")


def build():
    require_union_output()
    index = verify_evidence()
    OUT.mkdir(exist_ok=False)
    release_detectors(index)
    datasets(index.with_columns(pl.col.cohort.alias("scope")), V1 / "profile")
    report(V1)


if __name__ == "__main__":
    build()
