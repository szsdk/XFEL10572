"""Discover native suspects in fold zero and independently require the same evidence in fold one."""

import emcfile as ef
import numpy as np
import polars as pl
from common import OUT, PRIOR
from native import NATIVE

from xfel10572.native_quality import contributors


def neighbor_contrast(pixels, counts, good):
    dense = np.zeros(good.size, np.uint32)
    dense[pixels] = counts
    peers = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            row = (pixels // 128) % 64 + dr
            col = pixels % 64 + dc
            q = np.clip(pixels + dr * 128 + dc, 0, good.size - 1)
            use = (row >= 0) & (row < 64) & (col >= 0) & (col < 64) & good[q]
            peers.append(np.where(use, dense[q], np.nan))
    return (1 + counts) / (1 + np.nanmedian(peers, axis=0))


def evidence():
    index = pl.read_parquet(OUT / "index.parquet")
    good = ef.detector(NATIVE).mask == 0
    mapping = contributors()
    prior = pl.read_parquet(PRIOR).filter(pl.col.masked)["pixel_id"].to_numpy()
    np.save(OUT / "bin1_to_bin4.npy", mapping)
    candidates, leads, availability = [], [], []
    for group in index.partition_by("cohort"):
        name = group["cohort"][0]
        runs = group["run"].unique().sort()
        events = pl.read_parquet([OUT / f"native/events{r:04d}.parquet" for r in runs])
        stats = pl.read_parquet([OUT / f"profile/frames{r:04d}.parquet" for r in runs])
        support = np.load(OUT / f"native/{name}.npz")
        availability.append(
            (name, int(good.sum()), int((good & (support["lit"] > 0)).sum()))
        )
        weak = events.filter(pl.col.weak > 0)
        low = stats.filter(pl.col.low_signal).with_columns(
            (pl.col.frame_id % 4096).alias("pulse")
        )
        # Explicit zeros on each previous lead, even in cohorts with no recurring events.
        coarse = pl.read_parquet([OUT / f"profile/events{r:04d}.parquet" for r in runs])
        leads.append(
            pl.DataFrame({"pixel": prior})
            .join(
                coarse.group_by("pixel").agg(
                    pl.col.events.sum(),
                    pl.col.weak_events.sum(),
                    pl.col.run.n_unique().alias("event_runs"),
                ),
                on="pixel",
                how="left",
            )
            .fill_null(0)
            .with_columns(pl.lit(name).alias("cohort"))
        )
        folds = []
        for f in (0, 1):
            ev = weak.filter(pl.col.fold == f)
            pulses = ev.group_by("pixel", "pulse").agg(
                pl.col.weak.sum(), pl.col.run.n_unique().alias("runs")
            )
            sites = (
                ev.group_by("pixel")
                .agg(
                    pl.col.weak.sum().alias("total"),
                    pl.col.run.n_unique().alias("run_count"),
                )
                .join(
                    pulses.group_by("pixel").agg(
                        pl.col.pulse.n_unique().alias("pulse_count"),
                        pl.col.weak.max().alias("max_pulse"),
                    ),
                    on="pixel",
                )
            )
            pix = sites["pixel"].to_numpy().astype(int)
            n = sites["total"].to_numpy().astype(np.int64)
            sites = sites.with_columns(
                pl.Series("contrast", neighbor_contrast(pix, n, good)),
                pl.lit(low.filter(pl.col.fold == f).height).alias("low_frames"),
            )
            nruns = min(3, max(1, len(runs) // 2))
            base = sites.filter(
                (pl.col.total >= 8)
                & (pl.col.total >= 0.0005 * pl.col.low_frames)
                & (pl.col.contrast >= 12)
                & (pl.col.run_count >= nruns)
                & (pl.col.pulse_count >= 6)
                & (pl.col.max_pulse <= pl.col.total * 0.25)
            ).with_columns(pl.lit(-1).alias("pulse"))
            denom = (
                low.filter(pl.col.fold == f).group_by("pulse").len(name="pulse_frames")
            )
            single = (
                pulses.join(sites, on="pixel")
                .join(denom, on="pulse")
                .filter(
                    (pl.col.weak >= 8)
                    & (pl.col.weak >= 0.02 * pl.col.pulse_frames)
                    & (pl.col.weak >= 0.25 * pl.col.total)
                    & (pl.col.runs >= min(2, nruns))
                    & (pl.col.contrast >= 8)
                )
            )
            # Verify spatial contrast within the implicated pulse itself.
            singles = []
            for part in single.partition_by("pulse"):
                full = pulses.filter(pl.col.pulse == part["pulse"][0])
                ratios = neighbor_contrast(
                    full["pixel"].to_numpy().astype(int),
                    full["weak"].to_numpy().astype(np.int64),
                    good,
                )
                singles.append(
                    part.join(
                        full.select("pixel").with_columns(
                            pl.Series("pulse_contrast", ratios)
                        ),
                        on="pixel",
                    ).filter(pl.col.pulse_contrast >= 8)
                )
            single = (
                pl.concat(singles)
                if singles
                else single.head(0).with_columns(pl.lit(0.0).alias("pulse_contrast"))
            )
            scored = pl.concat([base, single], how="diagonal_relaxed").with_columns(
                pl.col.pulse.cast(pl.Int32)
            )
            folds.append(
                scored.rename(
                    {
                        c: f"{c}_f{f}"
                        for c in scored.columns
                        if c not in ("pixel", "pulse")
                    }
                )
            )
        tested = (
            folds[0]
            .join(folds[1], on=["pixel", "pulse"], how="full", coalesce=True)
            .with_columns(
                (pl.col.total_f0.is_not_null() & pl.col.total_f1.is_not_null()).alias(
                    "confirmed"
                ),
                pl.lit(name).alias("cohort"),
            )
        )
        tested = tested.with_columns(
            pl.Series("bin4", mapping[tested["pixel"].to_numpy()])
        )
        candidates.append(tested)
        print(
            name,
            tested.filter(pl.col.confirmed)
            .group_by(pl.col.pulse.eq(-1).alias("broad"))
            .agg(pl.len(), pl.col.pulse.n_unique()),
            flush=True,
        )
    pl.concat(candidates).write_parquet(OUT / "native_candidates.parquet")
    pl.concat(leads).write_parquet(OUT / "prior_leads.parquet")
    pl.DataFrame(
        availability, schema=["cohort", "usable_native", "observed_lit"], orient="row"
    ).write_csv(OUT / "coverage_pixels.csv")


if __name__ == "__main__":
    evidence()
