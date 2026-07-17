"""Join MCMC fits to pump-laser state and run-level pump conditions."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import polars as pl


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


def _parse_quantity(value: str, unit_pattern: str, field: str) -> float | None:
    text = value.strip()
    if not text:
        return None
    match = re.fullmatch(
        rf"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*{unit_pattern}",
        text,
        flags=re.IGNORECASE,
    )
    if match is None:
        raise ValueError(f"Cannot parse {field} value {value!r}")
    return float(match.group(1))


def read_run_conditions(path: Path) -> pl.DataFrame:
    """Read sample, delay, fluence and scheme from the variable-width run CSV."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    header_index = next(
        (index for index, row in enumerate(rows) if "Run No." in row), None
    )
    if header_index is None:
        raise ValueError(f"No 'Run No.' header found in {path}")
    header = rows[header_index]
    positions = {
        name: header.index(name)
        for name in (
            "Run No.",
            "Sample",
            "Laser On/Off scheme",
            "Laser Fluence",
            "Delay",
        )
    }
    records = []
    for row in rows[header_index + 1 :]:
        if len(row) <= max(positions.values()) or not row[positions["Run No."]].strip():
            continue
        try:
            run = int(row[positions["Run No."]])
        except ValueError:
            continue
        scheme = " ".join(
            row[positions["Laser On/Off scheme"]].strip().upper().split()
        )
        records.append(
            {
                "run": run,
                "sample": row[positions["Sample"]].strip() or None,
                "pump_laser_scheme_log": scheme or None,
                "laser_fluence_mj_cm2": _parse_quantity(
                    row[positions["Laser Fluence"]],
                    r"mJ\s*/\s*cm(?:\^?2|²)",
                    "Laser Fluence",
                ),
                "delay_ps": _parse_quantity(
                    row[positions["Delay"]], r"ps", "Delay"
                ),
            }
        )
    result = pl.DataFrame(records).with_columns(
        pl.col("run").cast(pl.Int16),
        pl.col("laser_fluence_mj_cm2").cast(pl.Float64),
        pl.col("delay_ps").cast(pl.Float64),
    )
    if result["run"].n_unique() != result.height:
        raise ValueError(f"Duplicate run numbers in {path}")
    return result


def load_hit_laser_metadata(metadata_dir: Path, runs: list[int]) -> pl.DataFrame:
    """Load only hit rows and laser columns needed by fitted EMC frames."""
    tables = []
    for run in sorted(set(runs)):
        path = metadata_dir / f"r{run:04d}_proc.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
        schema = pl.read_parquet_schema(path)
        required = {"run", "emc_id", "frame_id", "pump_laser_on", "pump_laser_scheme"}
        missing = required - set(schema)
        if missing:
            raise KeyError(f"{path} lacks columns {sorted(missing)}")
        tables.append(
            pl.scan_parquet(path)
            .filter(pl.col("emc_id").is_not_null())
            .select(required)
            .collect()
        )
    metadata = pl.concat(tables, how="vertical").with_columns(
        pl.col("run").cast(pl.Int16), pl.col("emc_id").cast(pl.Int64)
    )
    if metadata.select(pl.struct("run", "emc_id").n_unique()).item() != metadata.height:
        raise ValueError("Duplicate (run, emc_id) keys in VDS metadata")
    return metadata


def enrich_fits(
    fits: pl.DataFrame, metadata_dir: Path, run_info_file: Path
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Attach authoritative pulse states and run conditions, with a join audit."""
    runs = fits["run"].unique().sort().to_list()
    laser = load_hit_laser_metadata(metadata_dir, runs)
    conditions = read_run_conditions(run_info_file)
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
