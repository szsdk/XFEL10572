"""Verify clean worker inputs, match G4 assignments and plot paired detector diagnostics."""

import argparse
import json
from pathlib import Path

import emcfile as ef
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from aligned_mean import aligned_means, plot_aligned
from build import loss_table
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from measure import DEFAULT, ROOT, geometry, metadata
from scipy.ndimage import median_filter

from xfel10572.emc_source import BEAM, PatternSource
from xfel10572.emc_viewer import model_pixels, read_frame

MODEL, PIXEL = 1323, 39630


def match_controls(rows, examples):
    pool = rows.filter(~pl.col.example)
    used, matches = set(), []
    for row in examples.sort("hit_id").iter_rows(named=True):
        group = pool.filter(
            pl.col.run == row["run"],
            pl.col.pump_laser_on.eq_missing(row["pump_laser_on"]),
        )
        ordered = group.with_columns(
            (pl.col.photons_40_400 - row["photons_40_400"]).abs().alias("distance")
        ).sort("distance", "hit_id")
        match = next(i for i in ordered["hit_id"] if i not in used)
        used.add(match)
        matches.append((row["hit_id"], match))
    return pl.DataFrame(
        matches, schema={"example_id": pl.UInt64, "control_id": pl.UInt64}, orient="row"
    )


def get_raw(rows, ids):
    return np.stack(
        [
            ef.file_patterns(BEAM / f"emc/bin4/r{run:04d}.emc")[i][ids]
            for run, i in rows.select("run", "emc_id").iter_rows()
        ]
    )


def patch(ax, xy, values, vmax, missing):
    for rejected, color in [(False, None), (True, "#d1d1d1")]:
        use = missing == rejected
        patches = [Rectangle((x - 0.48, y - 0.48), 0.96, 0.96) for x, y in xy[use]]
        coll = PatchCollection(patches, cmap="magma", norm=Normalize(0, vmax))
        if rejected:
            coll.set_facecolor(color)
            coll.set_edgecolor("#747474")
            coll.set_hatch("//")
        else:
            coll.set_array(values[use])
        ax.add_collection(coll)
    ax.set(
        xlim=(-5.5, 5.5),
        ylim=(-5.5, 5.5),
        aspect="equal",
        xticks=[-4, 0, 4],
        yticks=[-4, 0, 4],
    )
    ax.set_facecolor("#f6f6f6")


def trace_models(out, rows, flags, ids, projected, bad):
    events = flags.filter(pl.col.pixel_id.is_in(ids[bad])).join(
        rows.filter(pl.col.example).select("hit_id", "model_id"), on="hit_id"
    )
    traces = []
    for group in rows.filter(pl.col.example).partition_by("model_id"):
        model = group["model_id"][0]
        gen = 0 if model < 256 else 1 + (model - 256) // 512
        start = 0 if gen == 0 else 256 + (gen - 1) * 512
        shard = (model - start) // (4 if gen else 8)
        path = (
            ROOT / f"iter{gen:04d}/patterns/{shard:04d}.parquet"
            if gen
            else ROOT / f"chunks/chunk_{shard:03d}.parquet"
        )
        training = pl.read_parquet(path)
        matches = events.filter(pl.col.model_id == model)
        trace = {
            "model_id": model,
            "source_generation": gen,
            "training_shard": str(path.relative_to(ROOT)),
            "exported_winners": group.height,
            "also_in_training": group.filter(
                pl.col.hit_id.is_in(training["frame_id"].implode())
            ).height,
            "isolated_events_at_masked_sites": matches.height,
        }
        if matches.height:
            top = (
                matches.group_by("pixel_id")
                .len()
                .sort(["len", "pixel_id"], descending=[True, False])
                .row(0, named=True)
            )
            index = np.searchsorted(ids, top["pixel_id"])
            trace.update(
                top_site=top["pixel_id"],
                top_events=top["len"],
                top_site_model_radius=float(np.linalg.norm(projected.coor[index])),
                top_events_in_training=matches.filter(
                    pl.col.pixel_id == top["pixel_id"],
                    pl.col.hit_id.is_in(training["frame_id"].implode()),
                ).height,
            )
        traces.append(trace)
    pl.from_dicts(traces).sort("model_id").write_csv(out / "model_traces.csv")


def validate(out):
    original = metadata()
    folder = out / "dataset"
    kept = pl.read_parquet(folder / "selection.parquet")
    rejected = pl.read_parquet(out / "rejected.parquet")
    all_decisions = pl.concat([kept, rejected])
    assert (
        all_decisions["frame_id"].n_unique() == all_decisions.height == original.height
    )
    assert not all_decisions.join(
        original, on=["run", "emc_id", "frame_id"], how="anti"
    ).height
    rows = original.join(
        all_decisions.select("frame_id", "clean_photons_40_400", "rejected"),
        on="frame_id",
        validate="1:1",
    )
    examples = rows.filter(pl.col.example, pl.col.model_id == MODEL).sort("hit_id")
    pairs = match_controls(rows, examples)
    pairs.write_parquet(out / "validation_pairs.parquet")
    controls = pairs.join(
        rows, left_on="control_id", right_on="hit_id", maintain_order="left"
    )
    det, ids, _ = geometry()
    scores = pl.read_parquet(out / "pixel_scores.parquet").sort("pixel_id")
    bad = scores["masked"].to_numpy()
    pos = np.flatnonzero(ids == PIXEL).item()
    assert bad[pos]
    clean = PatternSource(folder / "selection.parquet")
    combined = ef.detector(folder / "detector.h5")
    expected = det.mask.copy()
    expected[ids[bad]] = 2
    assert np.array_equal(expected, combined.mask)
    assert np.array_equal(det.coor, combined.coor) and np.array_equal(
        det.factor, combined.factor
    )
    assert np.array_equal(np.flatnonzero(clean.pixels), ids[~bad])
    bright = kept.sort("photons_40_400").row(int(kept.height * 0.99), named=True)
    probe = (
        pl.concat(
            [
                examples.select("frame_id"),
                controls.select("frame_id"),
                kept.sample(n=128, seed=143).select("frame_id"),
                kept.filter(pl.col.frame_id == bright["frame_id"]).select("frame_id"),
            ]
        )
        .unique()
        .sort("frame_id")
        .sample(fraction=1, shuffle=True, seed=143)
    )
    tested = probe.join(kept, on="frame_id", maintain_order="left")
    photons, worker_det, hit_id = clean.read(probe)
    raw = get_raw(tested, ids)
    assert np.array_equal(hit_id, tested["frame_id"])
    assert np.array_equal(photons.todense(), raw[:, ~bad])
    assert np.array_equal(photons.sum(axis=1), tested["clean_photons_40_400"])
    assert ef.detectors_allclose(
        worker_det, ef.project_detector_to_2d(det[ids[~bad]], pixel_space="real")
    )
    row = tested.row(0, named=True)
    display = read_frame(row, folder)
    rendered = ef.detector_renderer(det[ids[~bad]]).render(raw[0, ~bad])
    np.testing.assert_equal(display.filled(np.nan), rendered.filled(np.nan))
    a, b = get_raw(examples, ids), get_raw(controls, ids)
    # Choose a conspicuous affected frame whose paired control has no counts at this site.
    j = int(np.argmax(np.where(b[:, pos] == 0, a[:, pos], -1)))
    spectra = [a[j], b[j], a.mean(axis=0), b.mean(axis=0)]
    titles = [
        f"Assigned hit {examples['hit_id'][j]}",
        f"Control hit {controls['control_id'][j]}",
        f"All {len(a)} winners of model {MODEL}",
        f"All {len(b)} paired controls",
    ]
    xy = (det.coor[ids, :2] - det.coor[PIXEL, :2]) / 4
    local = np.max(np.abs(xy), axis=1) < 5.5
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
    for col, (s, title) in enumerate(zip(spectra, titles)):
        vmax = max(1, a[j, pos]) if col < 2 else max(0.1, a[:, pos].mean())
        for after in range(2):
            ax = axes[after, col]
            patch(
                ax,
                xy[local],
                s[local],
                vmax,
                bad[local] if after else np.zeros(local.sum(), bool),
            )
            if after:
                ax.set_xlabel("Δqx / bin4 pitch")
            if col == 0:
                ax.set_ylabel(
                    ("Clean support" if after else "Original support")
                    + "\nΔqy / bin4 pitch"
                )
            ax.set_title(
                (title + "\n" if not after else "")
                + ("site excluded" if after else f"site = {s[pos]:.2f} photons")
            )
        fig.colorbar(
            plt.cm.ScalarMappable(norm=Normalize(0, vmax), cmap="magma"),
            ax=axes[:, col],
            location="bottom",
            shrink=0.78,
            label="photons per hit",
        )
    fig.suptitle(
        f"Fixed detector coordinates around bin4 pixel {PIXEL}\nHatching marks excluded measurements. Each pair uses the same intensity scale.",
        fontsize=14,
    )
    fig.savefig(out / "matched_detector.png", dpi=140)
    plt.close(fig)
    # Model 1323 originated in gen 3, shard 10 (four models per shard).
    gen = 1 + (MODEL - 256) // 512
    shard = (MODEL - (256 + (gen - 1) * 512)) // 4
    training = pl.read_parquet(ROOT / f"iter{gen:04d}/patterns/{shard:04d}.parquet")
    im = model_pixels(ROOT, gen, MODEL)
    axis = np.arange(im.shape[0]) - im.shape[0] // 2
    r = np.hypot(axis[:, None], axis)
    contrast = im / (0.01 + median_filter(im, size=5))
    ij = np.unravel_index(
        np.where((r >= 10) & (r <= 78), contrast, 0).argmax(), r.shape
    )
    projected = ef.project_detector_to_2d(det[ids], pixel_space="real")
    rp = np.linalg.norm(projected.coor[pos])
    best, means = aligned_means(a, projected, im, ~bad)
    assert np.isfinite([m[ij] for m in means]).all()
    examples.select("hit_id").with_columns(pl.Series("angle_degrees", best)).write_csv(
        out / "fixed_angles.csv"
    )
    plot_aligned(out, means, ij, MODEL, len(a))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), layout="constrained")
    axes[0].imshow(
        im, cmap="magma", origin="lower", vmin=0, vmax=np.quantile(im, 0.999)
    )
    axes[0].plot(ij[1], ij[0], "o", ms=13, mfc="none", mec="cyan")
    axes[0].set_title(
        f"Original model {MODEL}\npeak radius {r[ij]:.2f} • site radius {rp:.2f}"
    )
    axes[0].set_xlabel("Model pixel")
    bright_raw = raw[np.flatnonzero(hit_id == bright["frame_id"]).item()]
    vmax = np.quantile(bright_raw, 0.999)
    for ax, keep, title in [
        (axes[1], np.ones(len(ids), bool), "Original support"),
        (axes[2], ~bad, "Clean support"),
    ]:
        image = ef.detector_renderer(det[ids[keep]]).render(bright_raw[keep])
        ax.imshow(image, origin="lower", cmap="magma", vmin=0, vmax=vmax)
        ax.set_title(title + f"\n{bright_raw[keep].sum():,} measured photons")
        ax.set_xlabel("Assembled detector pixel")
    fig.suptitle(
        f"Registered model and a bright signal control (frame {bright['frame_id']})\nControl panels share a linear scale clipped at {vmax:.0f} photons.",
        fontsize=13,
    )
    fig.savefig(out / "model_and_signal.png", dpi=140)
    plt.close(fig)
    flags = pl.read_parquet(out / "isolated_peaks.parquet")
    trace_models(out, rows, flags, ids, projected, bad)
    at_site = flags.filter(pl.col.pixel_id == PIXEL).join(rows, on="hit_id")
    at_site.group_by("pulse_id", "run").agg(
        pl.len().alias("isolated_events"), pl.col.peak.median().alias("median_peak")
    ).sort("pulse_id", "run").write_csv(out / "site_pulse_events.csv")
    loss_table(
        all_decisions.with_columns(
            pl.lit("pulse_id").alias("group"),
            pl.col.pulse_id.cast(pl.String).alias("value"),
        )
    ).write_csv(out / "pulse_losses.csv")
    totals = (
        pl.read_parquet(out / "run_pixels.parquet")
        .group_by("pixel_id")
        .agg(pl.col.photons.sum())
        .sort("pixel_id")
    )
    radii = np.linalg.norm(det.coor[ids], axis=1)
    radial = totals.with_columns(
        pl.Series("masked", bad),
        pl.Series("radius_lower", 40 * (radii // 40).astype(int)),
    )
    radial.group_by("radius_lower").agg(
        pl.len().alias("original_sites"),
        (~pl.col.masked).sum().alias("clean_sites"),
        pl.col.photons.sum().alias("original_counts"),
        pl.col.photons.filter(~pl.col.masked).sum().alias("clean_counts"),
    ).sort("radius_lower").write_csv(out / "radial_support.csv")
    train_ids = set(training["frame_id"])
    summary = {
        "worker_frames": len(probe),
        "worker_pixels": int(clean.pixels.sum()),
        "model": MODEL,
        "pixel": PIXEL,
        "site_isolated_events": at_site.height,
        "site_event_pulses": at_site["pulse_id"].unique().sort().to_list(),
        "site_event_runs": at_site["run"].n_unique(),
        "original_model_peak_radius": float(r[ij]),
        "projected_site_radius": float(rp),
        "fixed_angle_peak_before_after": [float(m[ij]) for m in means],
        "winners": len(examples),
        "winners_in_training": len(train_ids.intersection(examples["frame_id"])),
        "site_peak_examples": int((a[:, pos] >= 8).sum()),
        "site_peak_controls": int((b[:, pos] >= 8).sum()),
        "site_peak_examples_in_training": sum(
            int(i in train_ids) for i in examples["frame_id"].to_numpy()[a[:, pos] >= 8]
        ),
        "mean_site_examples": float(a[:, pos].mean()),
        "mean_site_controls": float(b[:, pos].mean()),
        "max_control_count_gap": int(np.abs(a.sum(axis=1) - b.sum(axis=1)).max()),
        "bright_control_counts": [int(bright_raw.sum()), int(bright_raw[~bad].sum())],
        "isolated_before": flags.height,
        "isolated_after": flags.filter(~pl.col.pixel_id.is_in(ids[bad])).height,
        "masked": int(bad.sum()),
        "original_pixels": len(ids),
        "retained": kept.height,
        "rejected": rejected.height,
        "original_photons": int(all_decisions["photons_40_400"].sum()),
        "clean_photons": int(kept["clean_photons_40_400"].sum()),
        "median_frame_loss": kept["loss_fraction"].median(),
        "p95_frame_loss": kept["loss_fraction"].quantile(0.95),
        "max_frame_loss": kept["loss_fraction"].max(),
    }
    (out / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    validate(parser.parse_args().out)
