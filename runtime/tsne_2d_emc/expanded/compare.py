"""Summarize verified expanded generations and plot representative reconstructions."""

import argparse
import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.backends.backend_pdf import PdfPages
from prepare import ROOT

from xfel10572.emc_source import SAMPLES

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report import condition_distances


def page(sample, generation, pdf):
    root = ROOT / sample
    stage = root / f"iter{generation:04d}"
    stats = json.loads((stage / "summary.json").read_text())
    registries = [
        root / f"model_registry/iter{g:04d}.parquet" for g in range(generation + 1)
    ]
    models = pl.read_parquet(registries, columns=["model_id", "generation"]).sort(
        "model_id"
    )
    metadata = pl.read_parquet(root / "selection.parquet")
    assignments = pl.read_parquet(stage / "max_loglikeli.parquet")
    rows = metadata.join(
        assignments, left_on="frame_id", right_on="hit_id", validate="1:1"
    )
    assert len(rows) == stats["hits"] == len(metadata)
    strata = ["run", "pump_laser_on", "laser_fluence_mj_cm2", "delay_ps", "model_id"]
    rows.group_by(strata).len().sort(strata).write_parquet(
        stage / "condition_counts.parquet"
    )
    with h5py.File(stage / "loglikeli/cl.h5") as h:
        xy = h["tsne"][:]
    summary = (
        models.with_columns(pl.Series("x", xy[:, 0]), pl.Series("y", xy[:, 1]))
        .join(
            rows.group_by("model_id").agg(
                pl.len().alias("hits"),
                pl.col.run.n_unique().alias("runs"),
                pl.col.pump_laser_on.mean().alias("pump_on"),
                pl.col.photons_40_400.median().alias("median_photons"),
            ),
            on="model_id",
            how="left",
            maintain_order="left",
        )
        .with_columns(pl.col.hits.fill_null(0))
    )
    summary.write_csv(stage / "model_summary.csv")
    occupied = summary.filter(pl.col.hits > 0).sort(
        ["hits", "model_id"], descending=[True, False]
    )
    assert len(occupied) == stats["occupied"]
    fig = plt.figure(figsize=(11, 8), layout="constrained")
    fig.suptitle(
        f"{SAMPLES.get(sample, 'Au bipyramids 30–100 validation shard')} · generation {generation}\n"
        f"{len(rows):,} hits · {len(models):,} registered · {len(occupied):,} occupied"
    )
    grid = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(grid[0, :2])
    ax.scatter(*xy.T, s=5, color="0.82")
    points = ax.scatter(
        occupied["x"],
        occupied["y"],
        s=5 + 1000 * occupied["hits"] / len(rows),
        c=occupied["pump_on"],
        cmap="viridis",
        vmin=0,
        vmax=1,
    )
    fig.colorbar(points, ax=ax, label="Pump-on fraction among labeled hits")
    ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2", title="Model embedding")
    ax = fig.add_subplot(grid[0, 2:])
    ax.plot(np.arange(1, len(occupied) + 1), occupied["hits"])
    ax.set(
        xlabel="Occupancy rank",
        ylabel="Assigned hits",
        yscale="log",
        title="Winning population",
    )
    for col, row in enumerate(occupied.head(4).iter_rows(named=True)):
        image = (
            pl.scan_parquet(registries[row["generation"]])
            .filter(pl.col.model_id == row["model_id"])
            .select("model")
            .collect()["model"][0]
            .to_numpy()
        )
        ax = fig.add_subplot(grid[1, col])
        display = np.log1p(image)
        ax.imshow(
            display,
            origin="lower",
            cmap="inferno",
            vmin=0,
            vmax=np.quantile(display[image > 0], 0.995),
        )
        ax.set(
            title=f"Model {row['model_id']}\n{row['hits']:,} hits", xticks=[], yticks=[]
        )
    fig.text(
        0.5,
        0.008,
        "Four most occupied models; log intensity scaled per image.",
        ha="center",
        fontsize=8,
    )
    pdf.savefig(fig)
    plt.close(fig)
    _, paired_hits, crude, adjusted = condition_distances(
        rows, int(models["model_id"].max()) + 1
    )
    return {
        "sample": sample,
        "generation": generation,
        "hits": stats["hits"],
        "attempted": stats["attempted"],
        "registered": len(models),
        "occupied": len(occupied),
        "runs": rows["run"].n_unique(),
        "largest_fraction": occupied["hits"][0] / len(rows),
        "paired_run_hits": paired_hits,
        "pooled_pump_tv": crude,
        "run_standardized_pump_tv": adjusted,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--generation", type=int, choices=range(5), default=4)
    args = parser.parse_args()
    gen = 0 if args.pilot else args.generation
    label = "pilot" if args.pilot else f"comparison-g{gen}"
    with PdfPages(ROOT / f"{label}.pdf") as pdf:
        summaries = [
            page(sample, gen, pdf) for sample in (["pilot"] if args.pilot else SAMPLES)
        ]
    pl.DataFrame(summaries).write_csv(ROOT / f"{label}.csv")
