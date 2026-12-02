"""Independently verify the v2 seed tables, receipts, and coverage envelope."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import emcfile as ef
import numpy as np
import polars as pl

from check_release import check_receipts
from xfel10572.pr3d.inputs import InputRelease, sha256
from xfel10572.pr3d.selection.provenance import verify


def count_cells(selected):
    best, lower, upper = Counter(), Counter(), Counter()
    for row in selected.iter_rows(named=True):
        if row["best_size_eligible"]:
            best[row["best_polar_bin"], row["best_azimuth_bin"]] += 1
        if row["size_eligible_all"] and len(row["compatible_cells"]) == 1:
            lower[divmod(row["compatible_cells"][0], 6)] += 1
        upper.update(divmod(cell, 6) for cell in row["compatible_eligible_cells"])
    return best, lower, upper


def check_tables(root, release):
    results = root / "release"
    decisions = pl.read_parquet(results / "discovery_decisions.parquet")
    counts = pl.read_csv(results / "polar_azimuth_counts.csv")
    v1 = root.with_name("bp30-v1") / "release"
    detector = ef.detector(release.artifact("detector.h5"), normalize=False)
    radii = np.linalg.norm(detector.coor, axis=1)
    directly_checked = 0
    for stream in ("A", "B"):
        label = stream.lower()
        discovery = release.frames("discovery", stream).sort("run", "emc_id")
        stream_decisions = decisions.filter(pl.col.stream == stream)
        assert stream_decisions.select(discovery.columns).equals(discovery)
        reserved = release.artifact(f"reconstruction_{label}.parquet")
        assert sha256(results / reserved.name) == sha256(v1 / reserved.name) == sha256(reserved)
        assert not stream_decisions.filter(pl.col.mode_core & pl.col.mode_sensitivity).height
        core_mean = stream_decisions.filter("mode_core")["photons_r40_400"].mean()

        for cohort, file, field in (
            ("core", "seeds", "mode_core"), ("sensitivity", "ambiguity_sensitivity", "mode_sensitivity")
        ):
            table = pl.read_parquet(results / f"{file}_{label}.parquet")
            selected = stream_decisions.filter(field)
            assert selected.select(discovery.columns).equals(table.select(discovery.columns))
            assert selected["size_eligible_any"].all()
            assert table["selection_rank"].n_unique() == table.height
            assert np.all(table["initial_fluence"].to_numpy() == 1)
            raw = selected["photons_r40_400"].to_numpy()
            np.testing.assert_allclose(table["annular_count_factor"], raw / raw.mean())
            np.testing.assert_allclose(table["annular_count_factor_core_normalized"], raw / core_mean)
            if cohort == "core":
                assert selected["size_eligible_all"].all()
                assert selected["repeat_pass"].all()
                assert selected["sparse_cell_agrees"].all()
                assert not selected["archive_unresolved"].any()
                assert selected.group_by("run", "train_id").len()["len"].max() <= 2
                assert (selected["best_polar_bin"] == 4).mean() <= 0.4
            best, lower, upper = count_cells(selected)
            cells = counts.filter((pl.col.stream == stream) & (pl.col.cohort == cohort))
            assert cells.select("polar_bin", "azimuth_bin").unique().height == 30
            for row in cells.iter_rows(named=True):
                key = row["polar_bin"], row["azimuth_bin"]
                assert row["best_size_eligible"] == best[key]
                assert row["all_competitive_modes"] == lower[key]
                assert row["any_competitive_mode"] == upper[key]
                assert lower[key] <= best[key] <= upper[key]
            for sample in selected.sample(n=min(8, len(selected)), seed=10572).iter_rows(named=True):
                record = release.manifest["runs"][str(sample["run"])]["bin4"]
                direct = ef.file_patterns(record["path"])[sample["emc_id"]]
                for high in (240, 400):
                    pixels = (detector.mask == 0) & (radii >= 40) & (radii <= high)
                    assert direct[pixels].sum() == sample[f"photons_r40_{high}"]
                    directly_checked += 1
    return directly_checked


def check_allocations(root):
    with (root.parents[1] / "allocations.tsv").open() as file:
        ledger = list(csv.DictReader(file, delimiter="\t"))
    count = 0
    for receipt in root.rglob("receipt.json"):
        info = verify(receipt.parent)
        job = info["slurm_array"] or info["slurm_job"]
        if job is None:
            continue
        matching = [r for r in ledger if r["slurm_job_id"] == job]
        assert len(matching) == 1 and matching[0]["issue"] == "CNI-154"
        assert matching[0]["output_root_relative_to_rebuild_v1"] == str(
            receipt.parent.parent.relative_to(root.parents[1])
        )
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    release = InputRelease()
    v1 = root.with_name("bp30-v1")
    print(json.dumps({
        "v1_receipts_verified_against_code_and_measurement_manifest": check_receipts(v1, release),
        "v2_receipts_verified_against_code_and_measurement_manifest": check_receipts(root, release),
        "v2_slurm_tasks_with_allocation_records": check_allocations(root),
        "direct_discovery_annular_checks": check_tables(root, release),
    }, indent=2))


if __name__ == "__main__":
    main()
