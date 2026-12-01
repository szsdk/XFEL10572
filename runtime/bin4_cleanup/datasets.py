"""Apply one common detector per batch and account for every indexed frame."""

import json
import os

import emcfile as ef
import numpy as np
import polars as pl
from common import BEAM, EXPANDED, OUT, SAMPLES, geometry, source
from native import NATIVE, arrays
from numba import njit

from xfel10572.bin4_quality import COLUMNS, scan


@njit
def native_loss(one_idx, multi_idx, ones, multi, counts, good, band, masks, scope):
    totals = np.zeros((len(scope), band.max() + 1, 2), np.int64)
    for f, s in enumerate(scope):
        for i in range(one_idx[f], one_idx[f + 1]):
            p = ones[i]
            if good[p]:
                totals[f, band[p], 0] += 1
                totals[f, band[p], 1] += masks[s, p]
        for i in range(multi_idx[f], multi_idx[f + 1]):
            p = multi[i]
            if good[p]:
                totals[f, band[p], 0] += counts[i]
                totals[f, band[p], 1] += counts[i] * masks[s, p]
    return totals


def radial_table(radial, band, good, bad, n, name, scope, level):
    return pl.DataFrame(
        {
            "radius_lower": 40 * np.arange(radial.shape[0]),
            "original_photons": radial[:, 0],
            "removed_photons": radial[:, 1],
            "original_sites": np.bincount(band[good], minlength=len(radial)),
            "removed_sites": np.bincount(band[bad], minlength=len(radial)),
        }
    ).with_columns(
        pl.lit(n).alias("frames"),
        pl.lit(name).alias("cohort"),
        pl.lit(scope).alias("scope"),
        pl.lit(level).alias("bin"),
    )


def datasets(index=None, profile_dir=None):
    det, radius, neighbors = geometry()
    native = ef.detector(NATIVE)
    band1 = (np.linalg.norm(native.coor, axis=1) // 40).astype(np.int32)
    band4 = (radius // 40).astype(np.int32)
    base = OUT / "detectors"
    manifest = json.loads((base / "detectors.json").read_text())
    if index is None:
        routes = pl.read_csv(OUT / "routes.csv")
        index = pl.read_parquet(OUT / "index.parquet").join(
            routes, on=["cohort", "pulse_id"], how="left", validate="m:1"
        )
    if profile_dir is None:
        profile_dir = OUT / "profile"
    assert not index["scope"].null_count()
    groups, radial_records = [], []
    for group in index.partition_by("cohort"):
        name = group["cohort"][0]
        scopes = sorted(group["scope"].unique())
        group = group.with_columns(
            pl.col.scope.replace_strict({s: i for i, s in enumerate(scopes)})
            .cast(pl.Int16)
            .alias("scope_idx")
        )
        bad1 = np.zeros((len(scopes), native.num_pix), bool)
        bad4 = np.zeros((len(scopes), det.num_pix), bool)
        for i, s in enumerate(scopes):
            bad1[i, manifest[s]["bin1_added"]] = True
            bad4[i, manifest[s]["bin4_added"]] = True
        radii1 = np.zeros((len(scopes), band1.max() + 1, 2), np.int64)
        radii4 = np.zeros((len(scopes), band4.max() + 1, 2), np.int64)
        batches = []
        for g in group.partition_by("run"):
            g = g.sort("emc_id")
            run = g["run"][0]
            sc = g["scope_idx"].to_numpy()
            coarse = ef.file_patterns(source(run))[:]
            stats, r4, _ = scan(coarse, det, radius, neighbors, bad4, sc)
            raw = ef.file_patterns(BEAM / "emc" / source(run).name)[:]
            r1 = native_loss(*arrays(raw), native.mask == 0, band1, bad1, sc)
            np.add.at(radii1, sc, r1)
            np.add.at(radii4, sc, r4)
            before = pl.read_parquet(profile_dir / f"frames{run:04d}.parquet")
            np.testing.assert_array_equal(before["frame_id"], g["frame_id"])
            np.testing.assert_array_equal(before["photons_all_good"], stats[:, 0])
            np.testing.assert_array_equal(before["photons_40_400"], stats[:, 1])
            batches.append(
                g.hstack(pl.DataFrame(stats, schema=COLUMNS)).with_columns(
                    before["fold"],
                    before["low_signal"],
                    before["low_signal_cut"],
                    pl.Series("native_photons", r1[:, :, 0].sum(axis=1)),
                    pl.Series("native_removed", r1[:, :, 1].sum(axis=1)),
                )
            )
        rows = pl.concat(batches)
        worker_support = (
            (det.mask == 0) & (radius >= 40) & (radius <= 400) & ~bad4
        ).sum(axis=1)
        rows = rows.with_columns(
            (pl.col.photons_40_400 - pl.col.removed_40_400).alias(
                "clean_photons_40_400"
            ),
            (pl.col.photons_all_good - pl.col.removed_all).alias("clean_photons_all"),
            pl.col.scope.replace_strict(
                {s: manifest[s]["native_sha256"] for s in scopes}
            ).alias("cleanup_bin1_sha256"),
            pl.col.scope.replace_strict(
                {s: manifest[s]["bin4_sha256"] for s in scopes}
            ).alias("cleanup_geometry_sha256"),
            pl.Series("worker_pixels", worker_support[rows["scope_idx"].to_numpy()]),
        )
        rows = rows.with_columns(
            pl.when(pl.col.clean_photons_40_400 == 0)
            .then(pl.lit("empty analysis annulus"))
            .when(
                (2 * pl.col.removed_40_400 >= pl.col.photons_40_400)
                & (pl.col.clean_photons_40_400 <= 0.1 * pl.col.low_signal_cut)
            )
            .then(pl.lit("majority defect loss and little residual signal"))
            .when(
                (pl.col.isolated_strips >= 3)
                & (pl.col.strip_occupancy >= 0.6 * pl.col.clean_lit)
            )
            .then(pl.lit("multiple isolated ASIC lines dominate occupied sites"))
            .when(
                (pl.col.isolated_clean >= 8)
                & (2 * pl.col.isolated_clean_photons >= pl.col.clean_photons_all)
            )
            .then(pl.lit("widespread isolated spikes dominate surviving counts"))
            .otherwise(pl.lit("retained"))
            .alias("decision")
        ).with_columns((pl.col.decision != "retained").alias("rejected"))
        if name in SAMPLES:
            earlier = pl.read_parquet(
                EXPANDED / name / "selection.parquet",
                columns=["frame_id", "photons_40_400", "photons_all_good"],
            )
            assert rows.join(earlier, on=earlier.columns, how="anti").is_empty()
        for scoped in rows.partition_by("scope"):
            s = scoped["scope"][0]
            i = scopes.index(s)
            for level, radial, band, good, bad in [
                (1, radii1, band1, native.mask == 0, bad1),
                (4, radii4, band4, det.mask == 0, bad4),
            ]:
                radial_records.append(
                    radial_table(
                        radial[i], band, good, bad[i], scoped.height, name, s, level
                    )
                )
            folder = OUT / "datasets" / s
            folder.mkdir(parents=True, exist_ok=False)
            os.symlink(
                os.path.relpath(base / s / "detector.h5", folder),
                folder / "detector.h5",
            )
            scoped.drop("scope_idx").filter(~pl.col.rejected).write_parquet(
                folder / "selection.parquet"
            )
        rows.filter(pl.col.rejected).drop("scope_idx").write_parquet(
            OUT / "datasets" / name / "rejected.parquet"
        )
        groups.append(rows.drop("scope_idx"))
    frames = pl.concat(groups)
    assert frames.height == frames["frame_id"].n_unique() == index.height
    frames.write_parquet(OUT / "coverage.parquet")
    pl.concat(radial_records).write_parquet(OUT / "radial.parquet")


if __name__ == "__main__":
    datasets()
