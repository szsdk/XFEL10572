"""Measure the additional cost of replacing pulse-scoped masks by their sample unions."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from common import KEYS, OUT
from union import V1, require_union_output


def compare():
    require_union_output()
    measures = [
        "native_removed",
        "removed_all",
        "removed_40_400",
        "excluded_annular_sites",
        "excluded_native_sites",
        "excluded_coarse_sites",
        "isolated_clean",
        "rejected",
    ]
    original = ["native_photons", "photons_all_good", "photons_40_400", "isolated_raw"]
    versions = []
    for path in (V1, OUT):
        manifest = json.loads((path / "detectors/detectors.json").read_text())
        rows = pl.read_parquet(path / "coverage.parquet").with_columns(
            (19524 - pl.col.worker_pixels).alias("excluded_annular_sites"),
            *[
                pl.col.scope.replace_strict(
                    {s: len(m[field]) for s, m in manifest.items()},
                    return_dtype=pl.Int64,
                ).alias(col)
                for field, col in [
                    ("bin1_added", "excluded_native_sites"),
                    ("bin4_added", "excluded_coarse_sites"),
                ]
            ],
        )
        versions.append(rows)
    old, new = versions
    identity = KEYS + ["cohort", "pulse_id"] + original
    paired = new.join(
        old.select(identity + measures), on=identity, validate="1:1", suffix="_v1"
    )
    assert paired.height == new.height == old.height
    for m in measures[:-2]:
        assert (paired[m] >= paired[m + "_v1"]).all(), m
    assert (paired["isolated_clean"] <= paired["isolated_clean_v1"]).all()
    result = []
    for dimension in ["all", "run", "pulse_id", "pump_laser_on"]:
        val = (
            pl.lit("all")
            if dimension == "all"
            else pl.col(dimension).cast(pl.String).fill_null("unknown")
        )
        t = (
            paired.with_columns(val.alias("value"))
            .group_by("cohort", "value")
            .agg(
                pl.len().alias("frames"),
                pl.col(original).sum(),
                *[
                    pl.col(m + suffix).cast(pl.Int64).sum().alias(m + label)
                    for m in measures
                    for suffix, label in [("", "_v2"), ("_v1", "_v1")]
                ],
            )
        )
        result.append(
            t.with_columns(
                pl.lit(dimension).alias("dimension"),
                *[
                    (pl.col(m + "_v2") - pl.col(m + "_v1")).alias(m + "_delta")
                    for m in measures
                ],
            )
        )
    comparison = pl.concat(result).sort("cohort", "dimension", "value")
    comparison.write_csv(OUT / "comparison.csv")
    radial = pl.read_csv(OUT / "radial.csv").join(
        pl.read_csv(V1 / "radial.csv"),
        on=[
            "cohort",
            "bin",
            "radius_lower",
            "original_site_frames",
            "original_photons",
        ],
        validate="1:1",
        suffix="_v1",
    )
    assert (
        radial.height
        == pl.read_csv(V1 / "radial.csv").height
        == pl.read_csv(OUT / "radial.csv").height
    )
    radial.with_columns(
        (pl.col.removed_photons - pl.col.removed_photons_v1).alias(
            "extra_removed_photons"
        ),
        (pl.col.removed_site_frames - pl.col.removed_site_frames_v1).alias(
            "extra_removed_site_frames"
        ),
    ).write_csv(OUT / "radial_comparison.csv")
    fig, axes = plt.subplots(
        2, 4, figsize=(13, 6), sharex=True, sharey=True, layout="constrained"
    )
    for ax, g in zip(
        axes.flat,
        radial.filter(pl.col.bin == 4)
        .sort("cohort", "radius_lower")
        .partition_by("cohort"),
    ):
        ax.axvspan(40, 400, color="#eef0f1")
        ax.plot(
            g["radius_lower"] + 20,
            100 * g["photon_loss_v1"],
            ".--",
            label="Pulse-scoped v1",
        )
        ax.plot(
            g["radius_lower"] + 20,
            100 * g["photon_loss"],
            ".-",
            label="Sample union v2",
        )
        ax.set_title(g["cohort"][0])
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
    fig.suptitle("Recorded bin4 photon loss by sample and native radius")
    fig.supxlabel("Native radius (40-unit bins, analysis annulus shaded)")
    fig.supylabel("Photons removed (%)")
    fig.savefig(OUT / "radial_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    compare()
