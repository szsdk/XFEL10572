"""Show the native contributor behind site 39630 and the radial cost of the cleanup."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from common import OUT

from xfel10572.native_quality import contributors


def figures():
    mapping = contributors()
    native = np.flatnonzero(mapping == 39630)
    rows = pl.read_parquet(OUT / "coverage.parquet")
    records = []
    for group in rows.partition_by("cohort"):
        name = group["cohort"][0]
        events = (
            pl.scan_parquet(
                [OUT / f"native/events{r:04d}.parquet" for r in group["run"].unique()]
            )
            .filter(pl.col.pixel.is_in(native))
            .collect()
        )
        for focal in (False, True):
            subset = group.filter((pl.col.pulse_id == 528) == focal, pl.col.low_signal)
            sums = (
                events.filter((pl.col.pulse == 528) == focal)
                .group_by("pixel")
                .agg(pl.col.weak.sum())
            )
            records.append(
                pl.DataFrame({"pixel": native})
                .join(sums, on="pixel", how="left")
                .fill_null(0)
                .with_columns(
                    pl.lit(focal).alias("pulse528"),
                    pl.lit(name).alias("cohort"),
                    pl.lit(subset.height).alias("weak_frames"),
                )
            )
    table = pl.concat(records)
    table.write_csv(OUT / "site39630.csv")
    fig, ax = plt.subplots(2, 4, figsize=(10, 5.6), layout="constrained")
    gold = ["bp20", "bp30", "rods", "spheres"]
    for j, name in enumerate(gold):
        for i, focal in enumerate([False, True]):
            g = table.filter(pl.col.cohort == name, pl.col.pulse528 == focal).sort(
                "pixel"
            )
            rate = 100 * g["weak"].to_numpy() / g["weak_frames"][0]
            m = ax[i, j].imshow(rate.reshape(4, 4), vmin=0, vmax=40, cmap="magma")
            k = list(g["pixel"]).index(634043)
            ax[i, j].text(
                k % 4,
                k // 4,
                f"{rate[k]:.1f}%",
                ha="center",
                va="center",
                color="cyan",
                weight="bold",
            )
            ax[i, j].set(
                xticks=[],
                yticks=[],
                xlabel=f"{g['weak_frames'][0]:,} low-signal frames",
            )
            if i == 0:
                ax[i, j].set_title(name)
            if j == 0:
                ax[i, j].set_ylabel("Pulse 528" if focal else "Other pulses")
    fig.colorbar(m, ax=ax, label="Isolated native peaks per 100 low-signal frames")
    fig.suptitle(
        "The 16 native contributors to bin4 site 39,630\nLabel marks native pixel 634,043"
    )
    fig.savefig(OUT / "native_pulse.png", dpi=150)
    plt.close(fig)
    r = pl.read_csv(OUT / "radial.csv").filter(pl.col.bin == 4)
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True, layout="constrained")
    for g in r.partition_by("cohort"):
        for a, col, label in zip(
            ax,
            ["photon_loss", "support_loss"],
            ["Photons removed (%)", "Site-exposures removed (%)"],
        ):
            a.plot(g["radius_lower"] + 20, 100 * g[col], ".-", label=g["cohort"][0])
            a.set_ylabel(label)
    for a in ax:
        a.axvspan(40, 400, color="grey", alpha=0.12)
        a.grid(alpha=0.22)
    ax[0].legend(ncol=4, fontsize=8)
    ax[1].set_xlabel("Native radius • 40-unit bins")
    fig.suptitle(
        "Cost of the derived bin4 masks on originally usable sites\nShading marks the worker analysis annulus"
    )
    fig.savefig(OUT / "radial.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    figures()
