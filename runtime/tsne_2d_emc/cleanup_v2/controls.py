"""Measure the radial distribution of every retained control frame with its own mask."""

import emcfile as ef
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from prepare import ROOT
from xfel10572.emc_source import PatternSource


def analyze(name, axis):
    folder = ROOT / name
    rows = pl.read_parquet(folder / "selection.parquet")
    source = PatternSource(folder / "selection.parquet")
    geometry = ef.detector(folder / "detector.h5")
    radii = np.linalg.norm(geometry.coor[source.pixels], axis=1)
    edges = np.linspace(40, 400, 91)
    sites = np.histogram(radii, edges)[0]
    by_run = []
    for (run,), subset in rows.group_by("run"):
        totals = np.zeros(len(radii), dtype=np.int64)
        for batch in subset.iter_slices(512):
            photons, _, ids = source.read(batch.select("frame_id"))
            np.testing.assert_array_equal(ids, batch["frame_id"])
            np.testing.assert_array_equal(
                photons.sum(axis=1), batch["clean_photons_40_400"]
            )
            totals += photons.sum(axis=0).astype(np.int64)
        counts = np.histogram(radii, edges, weights=totals)[0]
        assert counts.sum() == subset["clean_photons_40_400"].sum()
        by_run.append(
            pl.DataFrame(
                dict(
                    run=run,
                    frames=len(subset),
                    lower=edges[:-1],
                    upper=edges[1:],
                    photons=counts,
                    sites=sites,
                    site_frames=len(subset) * sites,
                )
            )
        )
    run_profiles = pl.concat(by_run).sort("run", "lower")
    run_profiles.write_csv(folder / "radial_by_run.csv")
    pooled = (
        run_profiles.group_by("lower")
        .agg(pl.col.photons.sum(), pl.col.site_frames.sum())
        .sort("lower")
    )
    axis.plot(
        pooled["lower"] + 2, pooled["photons"] / pooled["site_frames"], color="#165677"
    )
    axis.set(
        title=f"{rows['sample'][0]}\n{rows.height:,} frames · {len(by_run)} runs",
        xlabel="Native detector radius",
        yscale="log",
    )
    axis.grid(alpha=0.25)


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for name, axis in zip(("polystyrene", "agbe", "agcube"), axes):
        analyze(name, axis)
    axes[0].set_ylabel("Recorded photons / retained pixel / frame")
    fig.savefig(ROOT / "control-profiles.png", dpi=150)
