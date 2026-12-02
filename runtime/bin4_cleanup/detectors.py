"""Publish native baselines and scoped native mask files, then derive each bin4 detector."""

import json
import shutil

import h5py
import numpy as np
import polars as pl
from common import GEOMETRY, OUT, sha
from native import NATIVE
from spb_pipeline.reconstruction.detector import make_bin4_detector

from xfel10572.native_quality import contributors


def detectors():
    base = OUT / "detectors"
    base.mkdir(exist_ok=False)
    reference = base / "native_geometry.h5"
    shutil.copyfile(NATIVE, reference)
    assert sha(reference) == sha(NATIVE)
    with h5py.File(reference) as h:
        original = h["mask"][:]
        assert not h.attrs and all(not v.attrs for v in h.values())
        fields = sorted(set(h) - {"mask"})
    rows = pl.read_parquet(OUT / "index.parquet")
    candidates = pl.read_parquet(OUT / "native_candidates.parquet").filter(
        pl.col.confirmed
    )
    mapping = contributors()
    with h5py.File(GEOMETRY) as h:
        coarse = {k: v[()] for k, v in h.items()}
    manifest, routes = {}, []
    for group in rows.partition_by("cohort"):
        name = group["cohort"][0]
        found = candidates.filter(pl.col.cohort == name)
        broad = set(found.filter(pl.col.pulse == -1)["pixel"])
        variants = {}
        for pulse in group["pulse_id"].unique().sort():
            ids = tuple(
                sorted(broad | set(found.filter(pl.col.pulse == pulse)["pixel"]))
            )
            if ids not in variants:
                suffix = "base" if set(ids) == broad else f"p{pulse:04d}"
                scope = f"{name}/{suffix}"
                folder = base / scope
                folder.mkdir(parents=True)
                native = folder / "detector_bin1.h5"
                mask = original.copy()
                added = np.asarray(ids, dtype=int)
                assert np.all(mask[added] == 0)
                mask[added] = 2
                with h5py.File(native, "x") as h:
                    for k in fields:
                        h[k] = h5py.ExternalLink("../../native_geometry.h5", k)
                    h.create_dataset(
                        "mask", data=mask, compression="gzip", shuffle=True
                    )
                with h5py.File(native) as h:
                    np.testing.assert_array_equal(h["mask"][:], mask)
                    for k in fields:
                        assert (
                            h[k].file.filename.endswith("native_geometry.h5")
                            and h[k].name == "/" + k
                        )
                variants[ids] = scope
                manifest[scope] = {
                    "native_sha256": sha(native),
                    "bin1_added": ids,
                    "bin4_added": np.unique(
                        mapping[added][coarse["mask"][mapping[added]] == 0]
                    ).tolist(),
                }
            routes.append((name, pulse, variants[ids]))
    # All native detectors have been written and checked before any derived release.
    baseline = make_bin4_detector(reference, OUT / "baseline_derived.h5")
    with h5py.File(baseline) as h:
        for k, prior in coarse.items():
            np.testing.assert_array_equal(h[k][()], prior)
    for scope, metadata in manifest.items():
        folder = base / scope
        path = make_bin4_detector(folder / "detector_bin1.h5", folder / "detector.h5")
        expected = coarse["mask"].copy()
        expected[metadata["bin4_added"]] = 2
        with h5py.File(path) as h:
            assert sorted(h) == sorted(coarse)
            for k, prior in coarse.items():
                np.testing.assert_array_equal(
                    h[k][()], expected if k == "mask" else prior
                )
        metadata["bin4_sha256"] = sha(path)
    (base / "detectors.json").write_text(json.dumps(manifest, indent=2))
    pl.DataFrame(
        routes, schema=["cohort", "pulse_id", "scope"], orient="row"
    ).write_csv(OUT / "routes.csv")


if __name__ == "__main__":
    detectors()
