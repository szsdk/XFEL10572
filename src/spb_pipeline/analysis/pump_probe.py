"""Join MCMC fits to pump-laser state and run-level pump conditions."""

from __future__ import annotations

from pathlib import Path

import emcfile
import numpy as np
import polars as pl

from spb_pipeline.config import PipelineConfig
from spb_pipeline.db import load_run_info, open_databases, scan_frame_metadata


PARAMETERS: dict[str, tuple[str, str]] = {
    "length_nm": ("Length", "nm"),
    "diameter_nm": ("Middle diameter", "nm"),
    "end_diameter_nm": ("Flat-end diameter", "nm"),
    "aspect_ratio": ("Aspect ratio", ""),
    "abs_bend_deg": ("Absolute bend", "degrees"),
    "abs_twist_deg": ("Absolute twist", "degrees"),
    "corner_truncation": ("Corner truncation", ""),
    "volume_nm3": ("Volume", "nm³"),
    "max_score": ("Poisson score", ""),
}


def add_good_photon_counts(
    fits: pl.DataFrame, config: PipelineConfig
) -> pl.DataFrame:
    """Count photons on GOOD v3 bin4 pixels in the order of fitted frames."""
    detector_path = config.reconstruction_detector_file
    if detector_path is None:
        raise ValueError("experiment.reconstruction_detector_file is required")
    detector = emcfile.detector(detector_path)
    good = detector.mask == emcfile.PixelType.GOOD
    _, _, bin4_database = open_databases(config)
    patterns = bin4_database.query(fits)[:, good]
    counts = np.asarray(patterns.sum(axis=1)).reshape(-1)
    if len(counts) != fits.height:
        raise ValueError(f"Expected {fits.height} photon counts, got {len(counts)}")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("Good-pixel photon counts must be finite and non-negative")
    rounded = np.rint(counts)
    if not np.allclose(counts, rounded):
        raise ValueError("Sparse EMC data contain non-integral photon counts")
    return fits.with_columns(
        good_photon_count=pl.Series(rounded.astype(np.uint64), dtype=pl.UInt64)
    )


def select_bright_patterns(
    data: pl.DataFrame, minimum_good_photon_count: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Apply the reference strict good-photon threshold and return an audit."""
    if minimum_good_photon_count < 0:
        raise ValueError("minimum_good_photon_count must be non-negative")
    bright = data.filter(
        pl.col("good_photon_count") > minimum_good_photon_count
    )
    audit = pl.DataFrame(
        {
            "stage": [
                "selected MCMC fits",
                f"good_photon_count > {minimum_good_photon_count}",
            ],
            "frames": [data.height, bright.height],
            "fraction": [1.0, bright.height / data.height if data.height else 0.0],
        }
    )
    return bright, audit


def bright_fraction_coverage(
    data: pl.DataFrame, minimum_good_photon_count: int
) -> pl.DataFrame:
    """Audit bright-selection fractions by condition and scheduled state."""
    return (
        data.filter(
            pl.col("delay_ps").is_not_null(),
            pl.col("pump_laser_on").is_not_null(),
        )
        .group_by(
            "laser_fluence_mj_cm2",
            "delay_ps",
            "pump_laser_scheme",
            "pump_laser_on",
        )
        .agg(
            selected_frames=pl.len(),
            bright_frames=(
                pl.col("good_photon_count") > minimum_good_photon_count
            ).sum(),
            selected_runs=pl.col("run").n_unique(),
            bright_runs=pl.col("run")
            .filter(pl.col("good_photon_count") > minimum_good_photon_count)
            .n_unique(),
        )
        .with_columns(
            bright_fraction=pl.col("bright_frames") / pl.col("selected_frames")
        )
        .sort("laser_fluence_mj_cm2", "delay_ps", "pump_laser_on")
    )


def read_run_conditions(path: Path) -> pl.DataFrame:
    """Select pump conditions from the typed run metadata database."""
    return load_run_info(path).select(
        "run",
        "sample",
        pl.col("pump_laser_scheme").alias("pump_laser_scheme_log"),
        "laser_fluence_mj_cm2",
        "delay_ps",
    )


def load_hit_laser_metadata(metadata_dir: Path, runs: list[int]) -> pl.DataFrame:
    """Load only hit rows and laser columns needed by fitted EMC frames."""
    required = {"run", "emc_id", "frame_id", "pump_laser_on", "pump_laser_scheme"}
    metadata = (
        scan_frame_metadata(metadata_dir, runs)
        .filter(pl.col("emc_id").is_not_null())
        .select(required)
        .collect()
    ).with_columns(
        pl.col("run").cast(pl.Int16), pl.col("emc_id").cast(pl.Int64)
    )
    if metadata.select(pl.struct("run", "emc_id").n_unique()).item() != metadata.height:
        raise ValueError("Duplicate (run, emc_id) keys in VDS metadata")
    return metadata


def enrich_fits(
    fits: pl.DataFrame, metadata_dir: Path, run_database_file: Path
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Attach authoritative pulse states and run conditions, with a join audit."""
    runs = fits["run"].unique().sort().to_list()
    laser = load_hit_laser_metadata(metadata_dir, runs)
    conditions = read_run_conditions(run_database_file)
    enriched = fits.join(
        laser, on=("run", "emc_id"), how="left", suffix="_vds"
    ).join(conditions, on="run", how="left")
    if "frame_id_vds" in enriched.columns:
        enriched = enriched.with_columns(
            vds_metadata_matched=pl.col("frame_id_vds").is_not_null()
        )
        mismatched = enriched.filter(
            pl.col("frame_id_vds").is_not_null()
            & (pl.col("frame_id") != pl.col("frame_id_vds"))
        ).height
        if mismatched:
            raise ValueError(f"{mismatched} fitted frame IDs disagree with VDS metadata")
        enriched = enriched.drop("frame_id_vds")
    else:
        enriched = enriched.with_columns(vds_metadata_matched=pl.lit(False))
    scheme_mismatch = enriched.filter(
        pl.col("pump_laser_scheme").is_not_null()
        & pl.col("pump_laser_scheme_log").is_not_null()
        & (pl.col("pump_laser_scheme") != pl.col("pump_laser_scheme_log"))
    ).height
    if scheme_mismatch:
        raise ValueError(f"{scheme_mismatch} rows have inconsistent laser schemes")
    audit = pl.DataFrame(
        {
            "stage": [
                "selected MCMC fits",
                "matched to VDS hit metadata",
                "known pulse laser state",
                "known run delay",
                "known delay and pulse state",
                "pump-on frames used for trends",
                "pump-off frames used for trends",
            ],
            "frames": [
                enriched.height,
                enriched.filter(pl.col("vds_metadata_matched")).height,
                enriched.filter(pl.col("pump_laser_on").is_not_null()).height,
                enriched.filter(pl.col("delay_ps").is_not_null()).height,
                enriched.filter(
                    pl.col("delay_ps").is_not_null()
                    & pl.col("pump_laser_on").is_not_null()
                ).height,
                enriched.filter(
                    pl.col("delay_ps").is_not_null()
                    & pl.col("pump_laser_on").eq(True)
                ).height,
                enriched.filter(
                    pl.col("delay_ps").is_not_null()
                    & pl.col("pump_laser_on").eq(False)
                ).height,
            ],
        }
    )
    return enriched, audit


def summarize_run_states(data: pl.DataFrame) -> pl.DataFrame:
    """Return one robust parameter estimate per run and laser state."""
    valid = data.filter(
        pl.col("pump_laser_on").is_not_null(), pl.col("delay_ps").is_not_null()
    )
    id_columns = [
        "run",
        "sample",
        "pump_laser_scheme",
        "laser_fluence_mj_cm2",
        "delay_ps",
        "pump_laser_on",
    ]
    frames = []
    for parameter, (label, unit) in PARAMETERS.items():
        frames.append(
            valid.group_by(id_columns)
            .agg(
                frames=pl.len(),
                median=pl.col(parameter).median().cast(pl.Float64),
                q25=pl.col(parameter).quantile(0.25).cast(pl.Float64),
                q75=pl.col(parameter).quantile(0.75).cast(pl.Float64),
            )
            .with_columns(
                parameter=pl.lit(parameter),
                parameter_label=pl.lit(label),
                unit=pl.lit(unit),
            )
        )
    return pl.concat(frames, how="vertical").sort(
        "parameter", "laser_fluence_mj_cm2", "delay_ps", "run", "pump_laser_on"
    )


def within_run_effects(run_states: pl.DataFrame) -> pl.DataFrame:
    """Calculate ON minus OFF median shifts, using each run as its own control."""
    identifiers = [
        "run",
        "sample",
        "pump_laser_scheme",
        "laser_fluence_mj_cm2",
        "delay_ps",
        "parameter",
        "parameter_label",
        "unit",
    ]
    on = run_states.filter(pl.col("pump_laser_on")).select(
        identifiers,
        on_frames=pl.col("frames"),
        on_median=pl.col("median"),
        on_q25=pl.col("q25"),
        on_q75=pl.col("q75"),
    )
    off = run_states.filter(~pl.col("pump_laser_on")).select(
        identifiers,
        off_frames=pl.col("frames"),
        off_median=pl.col("median"),
        off_q25=pl.col("q25"),
        off_q75=pl.col("q75"),
    )
    return (
        on.join(off, on=identifiers, how="inner")
        .with_columns(delta_on_minus_off=pl.col("on_median") - pl.col("off_median"))
        .sort("parameter", "laser_fluence_mj_cm2", "delay_ps", "run")
    )


def summarize_condition_effects(effects: pl.DataFrame) -> pl.DataFrame:
    """Aggregate within-run effects across replicate runs at each condition."""
    return (
        effects.group_by(
            "parameter",
            "parameter_label",
            "unit",
            "laser_fluence_mj_cm2",
            "delay_ps",
        )
        .agg(
            runs=pl.len(),
            positive_runs=(pl.col("delta_on_minus_off") > 0).sum(),
            negative_runs=(pl.col("delta_on_minus_off") < 0).sum(),
            median_delta=pl.col("delta_on_minus_off").median(),
            q25_delta=pl.col("delta_on_minus_off").quantile(0.25),
            q75_delta=pl.col("delta_on_minus_off").quantile(0.75),
            mean_delta=pl.col("delta_on_minus_off").mean(),
        )
        .with_columns(
            sign_consistent=(pl.max_horizontal("positive_runs", "negative_runs") == pl.col("runs"))
        )
        .sort("parameter", "laser_fluence_mj_cm2", "delay_ps")
    )


def condition_coverage(data: pl.DataFrame) -> pl.DataFrame:
    """Audit counts without treating frames as independent replicates."""
    return (
        data.filter(
            pl.col("delay_ps").is_not_null(),
            pl.col("pump_laser_on").is_not_null(),
        )
        .group_by(
            "laser_fluence_mj_cm2",
            "delay_ps",
            "pump_laser_scheme",
            "pump_laser_on",
        )
        .agg(frames=pl.len(), runs=pl.col("run").n_unique())
        .sort("laser_fluence_mj_cm2", "delay_ps", "pump_laser_on")
    )
