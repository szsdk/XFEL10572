"""Verify stage receipts, code history, mask counts and train isolation independently."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import emcfile as ef
import numpy as np
import polars as pl

from xfel10572.pr3d.inputs import InputRelease, sha256
from xfel10572.pr3d.selection.provenance import HERE, verify


def check_receipts(output, release):
    repo = HERE.parents[3]
    sources = {
        file.name: file.relative_to(repo)
        for directory in (HERE, repo / "runtime/pr_assisted_3d/selection")
        for file in directory.glob("*")
        if file.is_file()
    }
    sources["inputs.py"] = Path("src/xfel10572/pr3d/inputs.py")
    digest = sha256(release.path / "manifest.json")
    checked = {}
    count = 0
    for receipt in output.rglob("receipt.json"):
        info = verify(receipt.parent)
        spec = info["binding"]
        assert spec["input_manifest"] == digest
        stream = spec["stream"].lower()
        assert spec["frozen_partition"] == release.manifest["artifacts"][f"discovery_{stream}.parquet"]
        for name, fingerprint in [*spec["source"].items(), ("uv.lock", spec["lock"])]:
            path = "uv.lock" if name == "uv.lock" else sources[name]
            key = info["revision"], path
            if key not in checked:
                data = subprocess.check_output(["git", "show", f"{key[0]}:{key[1]}"], cwd=repo)
                checked[key] = hashlib.sha256(data).hexdigest()
            assert checked[key] == fingerprint, (receipt, name)
        count += 1
    assert count > 0
    return count


def check_counts(output, release):
    bundle = output / "release"
    rows = pl.read_parquet(bundle / "discovery_decisions.parquet")
    detector = ef.detector(release.artifact("detector.h5"), normalize=False)
    r = np.linalg.norm(detector.coor, axis=1)
    annuli = {
        "photons_r40_220": (40, 220), "photons_r40_240": (40, 240),
        "photons_r40_400": (40, 400), "photons_r420_600": (420, 600),
    }
    directly_checked = 0
    cross_access_rejected = 0
    scopes = []
    for stream in ("A", "B"):
        seeds = pl.read_parquet(bundle / f"seeds_{stream.lower()}.parquet")
        source = release.open("discovery", stream)
        assert not seeds.join(source.frames, on=source.frames.columns, how="anti",
                              nulls_equal=True).height
        assert seeds["pump_laser_on"].null_count() == 0
        assert not seeds["pump_laser_on"].any()
        assert seeds.group_by("run", "train_id").len()["len"].max() <= 2
        assert np.all(seeds["initial_fluence"].to_numpy() == 1)
        assert np.isclose(seeds["annular_count_factor"].mean(), 1)
        selected_features = rows.filter(pl.col.selected & (pl.col.stream == stream))
        assert set(selected_features["frame_id"]) == set(seeds["frame_id"])
        assert selected_features["polar_bin"].n_unique() == 5
        assert selected_features["azimuth_bin"].n_unique() == 6
        assert (selected_features["polar_bin"] == 4).mean() <= 0.4
        sampled = selected_features.sample(n=8, seed=7154)
        counts, support, ids = source.read(sampled.select("frame_id"))
        frozen_support = (detector.mask == 0) & (r >= 40) & (r <= 400)
        np.testing.assert_array_equal(ids, sampled["frame_id"])
        np.testing.assert_array_equal(detector.factor[frozen_support], support.factor)
        for i, sample in enumerate(sampled.iter_rows(named=True)):
            record = release.manifest["runs"][str(sample["run"])]["bin4"]
            direct = ef.file_patterns(record["path"])[sample["emc_id"]]
            np.testing.assert_array_equal(direct[frozen_support], counts[i])
            for photon_count, (low, high) in annuli.items():
                pixels = (detector.mask == 0) & (r >= low) & (r <= high)
                assert direct[pixels].sum() == sample[photon_count], photon_count
            directly_checked += 1
        alternate = "B" if stream == "A" else "A"
        for partition, other in (("discovery", alternate), ("reconstruction", stream)):
            try:
                release.open(partition, other).read(seeds.head(2))
            except KeyError:
                cross_access_rejected += 1
            else:
                raise AssertionError("Loader accepted frames across a frozen train partition")
        reconstruction = bundle / f"reconstruction_{stream.lower()}.parquet"
        assert sha256(reconstruction) == release.manifest["artifacts"][reconstruction.name]
        scopes.extend([seeds.select("run", "train_id").unique(),
                       pl.read_parquet(reconstruction).select("run", "train_id").unique()])
    evaluation = release.frames("evaluation").select("run", "train_id").unique()
    scopes.append(evaluation)
    assert pl.concat(scopes).unique().height == sum(len(p) for p in scopes)
    return directly_checked, cross_access_rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    release = InputRelease()
    receipt_count = check_receipts(args.output, release)
    direct, rejected = check_counts(args.output, release)
    print(json.dumps({
        "receipts_validated_against_code_and_measurement_manifest": receipt_count,
        "seed_frames_checked_against_direct_integer_photons": direct,
        "annular_feature_checks": 4 * direct,
        "cross_partition_requests_rejected": rejected,
        "evaluation_identity_only": True,
    }, indent=2))


if __name__ == "__main__":
    main()
