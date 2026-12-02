"""Compare the frame cut with permanent v3 masking against the same v2 denominator."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from prepare import ROOT


def main():
    rows = pl.read_parquet(ROOT / "coverage.parquet")
    totals = rows.group_by("cohort").agg(
        pl.col.worker_pixels.sum().alias("pixel_frames"),
        pl.col.clean_photons_40_400.sum().alias("photons"),
    )
    costs = pl.read_csv(ROOT / "coverage.csv").join(totals, on="cohort", validate="1:1")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained", sharey=True)
    y = np.arange(len(costs))
    for ax, unit, label in zip(
        axes, ("photons", "pixel_frames"), ("Recorded photons", "Pixel-frame exposure")
    ):
        for dy, prefix, strategy, color in [
            (-0.17, "excluded", "Reject 388 frames", "#175a78"),
            (0.17, "v3_mask_lost", "v3 mask only", "#be752b"),
        ]:
            ax.barh(
                y + dy,
                100 * costs[f"{prefix}_{unit}"] / costs[unit],
                height=0.31,
                label=strategy,
                color=color,
            )
        ax.set(
            yticks=y,
            yticklabels=costs["cohort"].to_list(),
            xlabel=f"{label} removed (% of v2)",
        )
        ax.grid(axis="x", alpha=0.2)
    axes[0].legend()
    fig.suptitle("Cost on measured support at native radii 40–400")
    fig.savefig(ROOT / "exclusion-cost.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
