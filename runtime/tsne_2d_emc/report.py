"""Generate the comparison, condition tables and portable viewer datasets."""

import argparse
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import emcfile as ef
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.backends.backend_pdf import PdfPages

from xfel10572.emc_source import RESULTS, SAMPLES

JOBS = {
    "control": 26066157,
    "bp20": 26066235,
    "bp30": 26066236,
    "rods": 26066237,
    "spheres": 26066238,
}
FIELDS = [
    "frame_id",
    "run",
    "train_id",
    "pulse_id",
    "emc_id",
    "sample",
    "pump_laser_on",
    "pump_laser_scheme",
    "laser_fluence_mj_cm2",
    "delay_ps",
    "pulse_energy_uJ",
    "transmission",
    "photons_250",
    "photons_350",
    "photons_all_good",
]


def condition_distances(rows, n_models):
    # Standardize both pump states to the same pooled frame weights across runs
    # containing both states. Unknown labels never enter either denominator.
    counts = (
        rows.drop_nulls("pump_laser_on")
        .group_by("run", "pump_laser_on", "model_id")
        .len()
    )
    mixtures = np.zeros((2, n_models))
    totals = np.zeros_like(mixtures)
    paired_runs = 0
    for run in counts.partition_by("run"):
        pair = np.zeros_like(mixtures)
        for state, model, number in run.select(
            "pump_laser_on", "model_id", "len"
        ).iter_rows():
            pair[int(state), model] = number
        totals += pair
        sizes = pair.sum(axis=1, keepdims=True)
        if sizes.min() > 0:
            paired_runs += 1
            mixtures += sizes.sum() * pair / sizes

    def tv(pair):
        normalized = pair / pair.sum(axis=1, keepdims=True)
        return abs(normalized[0] - normalized[1]).sum() / 2

    return paired_runs, int(mixtures[0].sum().round()), tv(totals), tv(mixtures)


def report(name, job, pdf):
    root = RESULTS / name / f"job-{job}"
    stage = root / "iter0001"
    metadata = pl.read_parquet(root / "selection.parquet", columns=FIELDS)
    best = pl.read_parquet(stage / "max_loglikeli.parquet")
    rows = metadata.join(best, left_on="frame_id", right_on="hit_id", validate="1:1")
    assert rows.height == best.height == metadata.height
    registry = sorted((root / "model_registry").glob("*.parquet"))
    models = pl.read_parquet(registry).sort("model_id")
    embed = ef.read_obj_h5(stage / "loglikeli/cl.h5")
    xy = embed["tsne"]
    labels = rows["model_id"].to_numpy()
    counts = np.bincount(labels, minlength=models.height)
    order = np.argsort(-counts)
    strata = [
        "run",
        "pump_laser_scheme",
        "pump_laser_on",
        "laser_fluence_mj_cm2",
        "delay_ps",
    ]
    rows.group_by(*strata, "model_id").len().sort(*strata, "model_id").write_csv(
        root / "condition_counts.csv"
    )
    summary = rows.group_by("model_id").agg(
        pl.len().alias("hits"),
        pl.col.pump_laser_on.mean().alias("pump_on_fraction"),
        pl.col.photons_350.median().alias("median_photons"),
        pl.col.run.n_unique().alias("runs"),
        pl.col.run.value_counts(sort=True)
        .first()
        .struct.field("count")
        .alias("dominant_run_hits"),
    )
    table = (
        models.select("model_id", "generation")
        .with_columns(pl.Series("tsne_x", xy[:, 0]), pl.Series("tsne_y", xy[:, 1]))
        .join(summary, on="model_id", how="left")
    )
    table.write_csv(root / "model_summary.csv")
    label = SAMPLES.get(name, "Larger bipyramid control · run 245")
    fig = plt.figure(figsize=(10.5, 6.7), layout="constrained")
    fig.suptitle(f"{label}  |  {rows.height:,} assigned patterns", fontsize=16)
    grid = fig.add_gridspec(2, 4, height_ratios=(1.65, 1))
    ax = fig.add_subplot(grid[0, :2])
    sizes = 18 + 950 * counts / counts.sum()
    sc = ax.scatter(
        *xy.T,
        s=sizes,
        c=table["pump_on_fraction"].to_numpy(),
        cmap="viridis",
        vmin=0,
        vmax=1,
        edgecolors="0.35",
        linewidths=0.5,
    )
    for i in order[:4]:
        ax.annotate(
            str(i), xy[i], xytext=(4, 4), textcoords="offset points", fontsize=8
        )
    ax.set(
        title="Model embedding · area scales with occupancy",
        xlabel="t-SNE 1",
        ylabel="t-SNE 2",
    )
    fig.colorbar(sc, ax=ax, label="Pump-on fraction among known states")
    ax = fig.add_subplot(grid[0, 2:])
    ax.bar(np.arange(len(counts)), counts[order] / rows.height * 100, color="#366a83")
    ax.set(
        title="Full selection by winning model",
        ylabel="Assigned hits (%)",
        xlabel="Local model ID",
    )
    ax.set_xticks(np.arange(len(counts)), order, rotation=90, fontsize=8)
    images = models["model"].to_numpy()[order[:4]]
    display = np.log1p(images)
    high = np.quantile(display[images > 0], 0.995)
    for col, model in enumerate(order[:4]):
        ax = fig.add_subplot(grid[1, col])
        im = ax.imshow(display[col], origin="lower", cmap="inferno", vmin=0, vmax=high)
        ax.set(
            title=f"Model {model} · {100 * counts[model] / rows.height:.1f}%",
            xticks=[],
            yticks=[],
        )
    fig.colorbar(im, ax=ax, label="log(1 + intensity)")
    pdf.savefig(fig)
    plt.close(fig)
    # Bundle both generations with original registry IDs, plus the compact fields
    # needed to join fitted frames to pump state and to read the original photons.
    with ZipFile(RESULTS / f"{name}-viewer.zip", "w", ZIP_DEFLATED) as z:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / "selection.parquet"
            metadata.write_parquet(path, compression="zstd", compression_level=9)
            z.write(path, f"{name}/selection.parquet")
        files = [
            *registry,
            root / "model_summary.csv",
            root / "condition_counts.csv",
            *root.glob("iter*/max_loglikeli.parquet"),
            *root.glob("iter*/loglikeli/cl.h5"),
        ]
        for path in files:
            z.write(path, f"{name}/{path.relative_to(root)}")
    paired, paired_hits, crude, adjusted = condition_distances(rows, len(counts))
    return {
        "sample": name,
        "job": job,
        "hits": rows.height,
        "runs": rows["run"].n_unique(),
        "models": len(counts),
        "occupied": int((counts > 0).sum()),
        "largest_id": int(order[0]),
        "largest_fraction": counts.max() / rows.height,
        "unknown_pump": rows["pump_laser_on"].null_count(),
        "paired_runs": paired,
        "paired_hits": paired_hits,
        "crude_pump_tv": crude,
        "run_standardized_pump_tv": adjusted,
        "photons_retained": rows["photons_350"].sum() / rows["photons_all_good"].sum(),
        "retention_p05": (rows["photons_350"] / rows["photons_all_good"]).quantile(
            0.05
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs",
        nargs=5,
        type=int,
        default=list(JOBS.values()),
        metavar=("CONTROL", "BP20", "BP30", "RODS", "SPHERES"),
    )
    jobs = dict(zip(JOBS, parser.parse_args().jobs, strict=True))
    with PdfPages(RESULTS / "gold-comparison.pdf") as pdf:
        summaries = [report(name, job, pdf) for name, job in jobs.items()]
    pl.DataFrame(summaries).write_csv(RESULTS / "comparison.csv")
