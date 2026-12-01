"""Audit per-condition losses, prior leads, run recurrence and native illumination."""

import json

import numpy as np
import polars as pl
from common import OUT, PRIOR


def summarize(g):
    return g.agg(
        pl.len().alias("frames"),
        pl.col.rejected.sum(),
        pl.col.native_photons.sum(),
        pl.col.native_removed.sum(),
        pl.col.photons_all_good.sum(),
        pl.col.removed_all.sum(),
        pl.col.photons_40_400.sum(),
        pl.col.removed_40_400.sum(),
        pl.col.worker_pixels.sum().alias("surviving_site_frames"),
        pl.col.isolated_raw.sum(),
        pl.col.isolated_clean.sum(),
        pl.col.isolated_strips.max(),
        pl.col.loss.median().alias("median_frame_loss"),
        pl.col.loss.quantile(0.95).alias("p95_frame_loss"),
        pl.col.loss.max().alias("max_frame_loss"),
    ).with_columns(
        (pl.col.frames - pl.col.rejected).alias("retained"),
        (pl.col.native_removed / pl.col.native_photons).alias("bin1_loss"),
        (pl.col.removed_all / pl.col.photons_all_good).alias("bin4_loss"),
        (pl.col.removed_40_400 / pl.col.photons_40_400).alias("annular_loss"),
        (
            1 - pl.col.surviving_site_frames / (19524 * pl.col.frames.cast(pl.Int64))
        ).alias("annular_support_loss"),
    )


def report(evidence_dir=OUT):
    rows = pl.read_parquet(OUT / "coverage.parquet").with_columns(
        (pl.col.removed_40_400 / pl.col.photons_40_400).alias("loss")
    )
    manifest = json.loads((OUT / "detectors/detectors.json").read_text())
    candidate = pl.read_parquet(evidence_dir / "native_candidates.parquet").filter(
        pl.col.confirmed
    )
    source_leads = pl.read_parquet(PRIOR).filter(pl.col.masked)["pixel_id"].to_numpy()
    cols = [
        "run",
        "pulse_id",
        "pump_laser_on",
        "run_type",
        "num_pulses",
        "repetition_rate_mhz",
        "transmission",
        "hit_rate",
        "laser_fluence_mj_cm2",
        "delay_ps",
        "pump_laser_scheme",
        "laser_wavelength_nm",
        "laser_beam_size",
        "laser_pulse_width_fs",
        "he_flow_rate",
        "co2_flow_mln_min",
        "n2_flow_ls_min",
        "dp_psi",
        "comments",
        "intensity",
        "scope",
        "pulse_energy_bin_uJ",
        "fold",
    ]
    results, summary, prior, recurrence = [], [], [], []
    for table in rows.partition_by("cohort"):
        name = table["cohort"][0]
        cuts = table["photons_40_400"].quantile
        q50, q90, q99 = (cuts(q) for q in (0.5, 0.9, 0.99))
        table = table.with_columns(
            pl.col.photons_40_400.cut([q50, q90, q99])
            .cast(pl.String)
            .alias("intensity"),
            (pl.col.pulse_energy_uJ / 100)
            .floor()
            .mul(100)
            .alias("pulse_energy_bin_uJ"),
        )
        for c in cols:
            t = (
                summarize(table.group_by("cohort", c))
                .rename({c: "value"})
                .with_columns(
                    pl.lit(c).alias("condition"),
                    pl.col.value.cast(pl.String).fill_null("unknown"),
                )
            )
            results.append(t)
        scopes = sorted(table["scope"].unique())
        scoped = candidate.filter(pl.col.cohort == name)
        summary.append(
            summarize(table.group_by("cohort")).with_columns(
                pl.lit(len(scopes)).alias("batches"),
                pl.lit(table["run"].n_unique()).alias("runs"),
                pl.lit(scoped["pixel"].n_unique()).alias("distinct_native_sites"),
                pl.lit(np.isin(source_leads, scoped["bin4"].to_numpy()).sum()).alias(
                    "prior_sites_with_native_evidence"
                ),
                pl.lit(min(len(manifest[s]["bin4_added"]) for s in scopes)).alias(
                    "min_bin4_added"
                ),
                pl.lit(max(len(manifest[s]["bin4_added"]) for s in scopes)).alias(
                    "max_bin4_added"
                ),
            )
        )
        # Count actual site support in every run; zero events are kept explicitly.
        for g in table.partition_by("run"):
            run = g["run"][0]
            evidence = pl.read_parquet(evidence_dir / f"native/events{run:04d}.parquet")
            for pulse_specific, sites in [
                (False, scoped.filter(pl.col.pulse == -1)),
                (True, scoped.filter(pl.col.pulse != -1)),
            ]:
                keys = ["pixel", "pulse"] if pulse_specific else ["pixel"]
                measurements = evidence.group_by(keys).agg(
                    pl.col.events.sum(), pl.col.weak.sum()
                )
                applicable = sites
                if pulse_specific:
                    applicable = sites.filter(
                        pl.col.pulse.is_in(g["pulse_id"].unique().implode())
                    )
                scores = (
                    applicable.select("pixel", "pulse")
                    .join(measurements, on=keys, how="left")
                    .fill_null(0)
                )
                recurrence.append(
                    scores.with_columns(
                        pl.lit(name).alias("cohort"), pl.lit(run).alias("run")
                    )
                )
        leads = pl.read_parquet(evidence_dir / "prior_leads.parquet").filter(
            pl.col.cohort == name
        )
        counts = scoped.group_by("bin4").agg(
            pl.col.pixel.n_unique().alias("confirmed_native_contributors"),
            pl.col.pulse.unique().sort().alias("native_scopes"),
        )
        prior.append(
            leads.join(
                counts, left_on="pixel", right_on="bin4", how="left"
            ).with_columns(pl.col.confirmed_native_contributors.fill_null(0))
        )
    pl.concat(summary).sort("cohort").write_csv(OUT / "cohorts.csv")
    pl.concat(results).sort("cohort", "condition", "value").write_csv(
        OUT / "conditions.csv"
    )
    pl.concat(prior, how="vertical_relaxed").write_parquet(
        OUT / "prior_lead_review.parquet"
    )
    pl.concat(recurrence, how="vertical_relaxed").write_parquet(
        OUT / "native_run_evidence.parquet"
    )
    radial = (
        pl.read_parquet(OUT / "radial.parquet")
        .group_by("cohort", "bin", "radius_lower")
        .agg(
            pl.col.original_photons.sum(),
            pl.col.removed_photons.sum(),
            (pl.col.original_sites * pl.col.frames.cast(pl.Int64))
            .sum()
            .alias("original_site_frames"),
            (pl.col.removed_sites * pl.col.frames.cast(pl.Int64))
            .sum()
            .alias("removed_site_frames"),
        )
        .with_columns(
            (pl.col.removed_photons / pl.col.original_photons).alias("photon_loss"),
            (pl.col.removed_site_frames / pl.col.original_site_frames).alias(
                "support_loss"
            ),
        )
    )
    radial.sort("cohort", "bin", "radius_lower").write_csv(OUT / "radial.csv")


if __name__ == "__main__":
    report()
