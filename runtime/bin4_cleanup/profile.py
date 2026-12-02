"""Measure full-frame quality and independent low-signal recurrence by run and pulse."""

import emcfile as ef
import numpy as np
import polars as pl
from common import OUT, geometry, source

from xfel10572.bin4_quality import COLUMNS, scan


def profile():
    det, radius, neighbors = geometry()
    out = OUT / "profile"
    frames = pl.read_parquet(OUT / "index.parquet")
    out.mkdir(exist_ok=True)
    for group in frames.partition_by("cohort"):
        runs = group["run"].unique().sort().to_list()
        for i, run in enumerate(runs):
            rows = group.filter(pl.col.run == run).sort("emc_id")
            raw = ef.file_patterns(source(run))[:]
            stats, _, events = scan(raw, det, radius, neighbors, np.zeros(65536, bool))
            med = np.median(stats[:, 1])
            trains = rows["train_id"].to_numpy()
            fold = (
                np.searchsorted(np.unique(trains), trains) % 2
                if len(runs) == 1
                else np.full(rows.height, i % 2)
            )
            weak = stats[:, 1] <= med
            stats_table = pl.DataFrame(stats, schema=COLUMNS).with_columns(
                rows["frame_id"],
                pl.Series("fold", fold.astype("int8")),
                pl.Series("low_signal", weak),
                pl.lit(med).alias("low_signal_cut"),
            )
            # Strip dominance is assessed on the surviving support in datasets.py.
            stats_table.drop("isolated_strips", "strip_occupancy").write_parquet(
                out / f"frames{run:04d}.parquet"
            )
            loc = np.repeat(np.arange(rows.height), raw.multi)[events]
            hit = pl.DataFrame(
                {
                    "pixel": raw.place_multi[events],
                    "run": np.int16(run),
                    "pulse": rows["pulse_id"].to_numpy()[loc].astype("int16"),
                    "fold": fold[loc].astype("int8"),
                    "low": weak[loc],
                }
            )
            hit.group_by("run", "fold", "pulse", "pixel").agg(
                pl.len().alias("events"), pl.col.low.sum().alias("weak_events")
            ).write_parquet(out / f"events{run:04d}.parquet")


if __name__ == "__main__":
    profile()
