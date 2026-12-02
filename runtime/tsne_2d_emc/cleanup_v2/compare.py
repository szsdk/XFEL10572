"""Compare cumulative partitions on identical frames and inspect matched G4 averages."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import PowerNorm
from study import BASELINE, ROOT
from scipy.ndimage import median_filter
from sklearn.metrics import adjusted_rand_score

from xfel10572.emc_source import SAMPLES
from xfel10572.emc_viewer import model_pixels

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from viewer import load_generation


def read_fit(root, generation):
    models, xy, assigned = load_generation(root, generation, include_images=False)
    return models.with_columns(
        pl.Series("x", xy[:, 0]), pl.Series("y", xy[:, 1])
    ), assigned


def summarize(sample, gen, old_root, root):
    old_models, old = read_fit(old_root, gen)
    models, cleaned = read_fit(root, gen)
    old = old.join(
        cleaned.select("hit_id"), on="hit_id", how="semi", maintain_order="left"
    )
    assert old["hit_id"].equals(cleaned["hit_id"])
    stats = json.loads((root / f"iter{gen:04d}/summary.json").read_text())
    assert len(models) == stats["registered"] and len(old) == stats["hits"]
    overlaps = old.select("hit_id", pl.col.model_id.alias("before")).join(
        cleaned.select("hit_id", pl.col.model_id.alias("after")),
        on="hit_id",
        validate="1:1",
    )
    pairs = overlaps.group_by("before", "after").len()
    pairs.sort("before", "after").write_parquet(
        root / f"iter{gen:04d}/matched_classes.parquet"
    )
    summary = dict(
        sample=sample,
        generation=gen,
        **stats,
        baseline_registered=len(old_models),
        baseline_occupied=old["model_id"].n_unique(),
        adjusted_rand=adjusted_rand_score(overlaps["before"], overlaps["after"]),
    )
    del summary["clcc_radius"]
    return summary, pairs, models, cleaned


def matched_page(pdf, sample, old_root, root, pairs, models):
    old_models, _ = read_fit(old_root, 4)
    top = (
        pairs.group_by("before")
        .agg(pl.col.len.sum())
        .sort(["len", "before"], descending=[True, False])
    )
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
    fig.suptitle(
        f"{SAMPLES[sample]} · three most occupied baseline classes and their largest overlaps"
    )
    matches = []
    for col, (before, total) in enumerate(top.head(3).iter_rows()):
        after, overlap = (
            pairs.filter(pl.col.before == before)
            .sort(["len", "after"], descending=[True, False])
            .select("after", "len")
            .row(0)
        )
        images = []
        record = dict(
            sample=sample,
            before=before,
            after=after,
            baseline_hits=total,
            shared_hits=overlap,
        )
        for label, mid, table, folder in (
            ("baseline", before, old_models, old_root),
            ("cleaned", after, models, root),
        ):
            born = table.filter(pl.col.model_id == mid)["generation"].item()
            img = model_pixels(folder, born, mid)
            grid = np.arange(len(img)) - len(img) // 2
            radius = np.hypot(grid[:, None], grid)
            support = (radius >= 10) & (radius <= 79)
            scale = img[support].mean()
            assert np.isfinite(scale) and scale > 0
            values = img / scale
            residual = values - median_filter(values, size=3)
            interior = (radius >= 12) & (radius <= 77)
            record[f"{label}_peak_above_local_median"] = float(residual[interior].max())
            images.append(np.where(support, values, np.nan))
        vmax = np.nanquantile(images, 0.995)
        for row, img in enumerate(images):
            ax = axes[row, col]
            view = ax.imshow(
                img, origin="lower", cmap="inferno", norm=PowerNorm(0.3, 0, vmax)
            )
            ax.set(
                xticks=[],
                yticks=[],
                title=(
                    f"Baseline {before} · {total:,} hits"
                    if row == 0
                    else f"Cleaned {after} · {overlap:,} shared hits"
                ),
            )
        fig.colorbar(
            view, ax=axes[:, col], location="bottom", label="Intensity / annular mean"
        )
        matches.append(record)
    pdf.savefig(fig)
    plt.close(fig)
    return matches


def overlays(pdf, sample, root, models, assigned):
    metadata = pl.read_parquet(root / "selection.parquet")
    rows = metadata.join(
        assigned.select("hit_id", "model_id"),
        left_on="frame_id",
        right_on="hit_id",
        validate="1:1",
    )
    assert rows.height == metadata.height == assigned.height
    fields = ["run", "pulse_id", "pump_laser_on", "delay_ps", "laser_fluence_mj_cm2"]
    rows.group_by("model_id", *fields).len().sort("model_id", *fields).write_parquet(
        root / "iter0004/condition_counts.parquet"
    )
    measures = rows.group_by("model_id").agg(
        pl.len().alias("hits"),
        pl.col.pump_laser_on.mean().alias("pump_on_fraction"),
        pl.col.pump_laser_on.null_count().alias("unknown_pump"),
        pl.col.run.median().alias("median_run"),
        pl.col.pulse_id.median().alias("median_pulse"),
        pl.col.clean_photons_40_400.median().alias("median_clean_photons"),
    )
    summary = models.join(measures, on="model_id", how="left").with_columns(
        pl.col.hits.fill_null(0)
    )
    summary.write_csv(root / "iter0004/model_summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    fig.suptitle(f"{SAMPLES[sample]} · G4 models weighted by occupancy")
    occupied = summary.filter(pl.col.hits > 0)
    for ax, field in zip(
        axes.flat,
        ("pump_on_fraction", "median_run", "median_pulse", "median_clean_photons"),
    ):
        ax.scatter(occupied["x"], occupied["y"], color="0.7", s=4)
        valid = occupied.drop_nulls(field)
        dots = ax.scatter(
            valid["x"],
            valid["y"],
            c=valid[field],
            s=2 + 2000 * valid["hits"] / len(rows),
        )
        fig.colorbar(dots, ax=ax, label=field.replace("_", " "))
        ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    summaries, matches = [], []
    with (
        PdfPages(ROOT / "matched-averages.pdf") as averages,
        PdfPages(ROOT / "overlays.pdf") as conditions,
    ):
        for sample in SAMPLES:
            old_root = BASELINE / sample
            root = ROOT / sample
            for gen in range(5):
                stats, pairs, models, assignments = summarize(
                    sample, gen, old_root, root
                )
                summaries.append(stats)
            matches.extend(
                matched_page(averages, sample, old_root, root, pairs, models)
            )
            overlays(conditions, sample, root, models, assignments)
    pl.DataFrame(summaries).write_csv(ROOT / "generation-comparison.csv")
    pl.DataFrame(matches).write_csv(ROOT / "representatives.csv")


if __name__ == "__main__":
    main()
