"""Build the source-referencing dataset and quantify losses on every original frame."""

import argparse
import shutil
from pathlib import Path

import emcfile as ef
import h5py
import numpy as np
import polars as pl
from measure import DEFAULT, fingerprint, geometry, metadata

from xfel10572.emc_source import BEAM, GEOMETRY


def pixel_scores(out, rows):
    det, ids, neighbors = geometry()
    runs = pl.read_parquet(out / "run_pixels.parquet").sort("run", "pixel_id")
    counts = runs["weak_three"].to_numpy().reshape(-1, len(ids))
    nweak = runs["weak_frames"].to_numpy().reshape(counts.shape)[:, 0]
    run = runs["run"].to_numpy().reshape(counts.shape)[:, 0]
    expected = np.broadcast_to(ids, counts.shape)
    assert np.array_equal(runs["pixel_id"].to_numpy().reshape(counts.shape), expected)
    n = (neighbors < len(ids)).sum(axis=1)
    scores = {
        "pixel_id": ids,
        "qx": det.coor[ids, 0],
        "qy": det.coor[ids, 1],
        "qz": det.coor[ids, 2],
        "neighbors": n,
    }
    weak_events = pl.read_parquet(out / "isolated_peaks.parquet").join(
        rows.filter(pl.col.photons_40_400 <= 500).select("hit_id", "run"),
        on="hit_id",
    )
    recurring_excess = n >= 3
    recurring_isolated = n >= 3
    for parity, label in enumerate(["even", "odd"]):
        fold = run % 2 == parity
        peaks = counts[fold].sum(axis=0)
        nearby = np.ma.array(np.append(peaks, 0)[neighbors], mask=neighbors == len(ids))
        median = np.ma.median(nearby, axis=1).filled(np.nan)
        ratio = (1 + peaks) / (1 + median)
        rate = peaks / nweak[fold].sum()
        recurring = (counts[fold] > 0).sum(axis=0)
        isolated = (
            weak_events.filter(pl.col.run % 2 == parity)
            .group_by("pixel_id")
            .agg(pl.len().alias("events"), pl.col.run.n_unique().alias("runs"))
        )
        aligned = (
            pl.DataFrame({"pixel_id": ids})
            .join(isolated, on="pixel_id", how="left", maintain_order="left")
            .fill_null(0)
        )
        isolated_rate = aligned["events"].to_numpy() / nweak[fold].sum()
        isolated_runs = aligned["runs"].to_numpy()
        recurring_isolated &= (isolated_rate >= 0.0005) & (isolated_runs >= 8)
        scores[f"{label}_isolated_rate"] = isolated_rate
        scores[f"{label}_isolated_runs"] = isolated_runs
        recurring_excess &= (rate >= 0.001) & (ratio >= 16) & (recurring >= 8)
        for key, array in {
            "rate": rate,
            "contrast": ratio,
            "runs": recurring,
            "peaks": peaks,
        }.items():
            scores[f"{label}_{key}"] = array
    return pl.DataFrame(scores).with_columns(
        pl.Series("recurring_excess", recurring_excess),
        pl.Series("recurring_isolated", recurring_isolated),
        pl.Series("masked", recurring_excess | recurring_isolated),
    )


def loss_table(rows):
    return (
        rows.group_by("group", "value")
        .agg(
            pl.len().alias("frames"),
            pl.col.rejected.sum(),
            pl.col.removed_photons.sum(),
            pl.col.photons_40_400.sum(),
            pl.col.loss_fraction.median().alias("median_frame_loss"),
            pl.col.loss_fraction.quantile(0.95).alias("p95_frame_loss"),
        )
        .with_columns(
            (pl.col.removed_photons / pl.col.photons_40_400).alias("pooled_loss")
        )
        .sort("group", "value")
    )


def build(out):
    if (out / "dataset").exists() or (out / "detector.h5").exists():
        raise FileExistsError("Choose a fresh measured output directory")
    cohort = metadata()
    pixels = pixel_scores(out, cohort)
    pixels.write_parquet(out / "pixel_scores.parquet")
    bad = pixels.filter(pl.col.masked)["pixel_id"].to_numpy()
    path = out / "detector.h5"
    shutil.copyfile(GEOMETRY, path)
    with h5py.File(path, "r+") as h:
        h["mask"][bad] = 2
    digest = fingerprint(path)
    stats = pl.read_parquet(out / "frame_scores.parquet")
    rows = cohort.join(stats, on="hit_id", validate="1:1")
    assert rows.height == stats.height == cohort.height
    parts = []
    for group in rows.sort("run", "emc_id").partition_by("run", maintain_order=True):
        raw = ef.file_patterns(BEAM / f"emc/bin4/r{group['run'][0]:04d}.emc")
        for batch in group.iter_slices(256):
            lost = raw[batch["emc_id"].to_numpy()][:, bad].sum(axis=1)
            parts.append(batch.with_columns(pl.Series("removed_photons", lost)))
    events = (
        pl.read_parquet(out / "isolated_peaks.parquet")
        .filter(~pl.col.pixel_id.is_in(bad))
        .group_by("hit_id")
        .len(name="remaining_isolated_peaks")
    )
    rows = (
        pl.concat(parts)
        .join(events, on="hit_id", how="left")
        .with_columns(
            pl.col.remaining_isolated_peaks.fill_null(0),
            (pl.col.removed_photons / pl.col.photons_40_400).alias("loss_fraction"),
            (pl.col.photons_40_400 - pl.col.removed_photons).alias(
                "clean_photons_40_400"
            ),
            pl.lit(digest).alias("cleanup_geometry_sha256"),
        )
        .with_columns((pl.col.loss_fraction >= 0.5).alias("rejected"))
        .with_columns(
            pl.when(pl.col.rejected)
            .then(pl.lit("majority of photons on confirmed defect sites"))
            .otherwise(pl.lit("retained after shared mask"))
            .alias("decision")
        )
    )
    assert rows.height == rows["hit_id"].n_unique()
    (out / "dataset").mkdir()
    path.rename(out / "dataset/detector.h5")
    cols = [
        "model_id",
        "loglikeli",
        "retained_candidates",
        "second_model_id",
        "second_loglikeli",
        "model_loglikeli_gap",
        "models_evaluated",
    ]
    selection = rows.drop("hit_id").rename({col: f"original_g4_{col}" for col in cols})
    selection.filter(~pl.col.rejected).write_parquet(out / "dataset/selection.parquet")
    selection.filter(pl.col.rejected).write_parquet(out / "rejected.parquet")
    groups = [
        "run",
        "pump_laser_on",
        "delay_ps",
        "laser_fluence_mj_cm2",
        "transmission",
        "example",
        "model_id",
        "repetition_rate_mhz",
        "num_pulses",
        "pump_laser_scheme",
        "laser_wavelength_nm",
        "laser_beam_size",
        "laser_pulse_width_fs",
    ]
    base = rows.select(
        "rejected", "removed_photons", "photons_40_400", "loss_fraction", *groups
    )
    summary = loss_table(
        base.unpivot(
            index=["rejected", "removed_photons", "photons_40_400", "loss_fraction"],
            on=groups,
            variable_name="group",
        )
    )
    summary.write_csv(out / "condition_losses.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    build(parser.parse_args().out)
