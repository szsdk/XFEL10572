"""Condition-dependent population statistics in a CLCC model t-SNE map."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import emcfile
import numpy as np
import polars as pl
from scipy.stats import chi2_contingency

from spb_pipeline.db import load_run_info, scan_frame_metadata


CONDITION_DIMENSIONS = {
    "pump": "pump_laser_on",
    "delay": "delay_ps",
    "fluence": "laser_fluence_mj_cm2",
}


def load_conditioned_tsne(
    iteration_dir: Path,
    metadata_dir: Path,
    run_database_file: Path,
) -> pl.DataFrame:
    """Join CLCC assignments and model coordinates to pulse/run conditions."""
    iteration_dir = Path(iteration_dir)
    workflow_dir = iteration_dir.parent
    assignments = pl.read_parquet(iteration_dir / "max_loglikeli.parquet").select(
        pl.col("hit_id").cast(pl.UInt64).alias("frame_id"),
        pl.col("model_id").cast(pl.UInt32),
        pl.col("loglikeli").cast(pl.Float64),
    )
    if assignments["frame_id"].n_unique() != assignments.height:
        raise ValueError("CLCC assignments contain duplicate frame IDs")

    frame_index = pl.read_parquet(workflow_dir / "frame_id.parquet").select(
        pl.col("frame_id").cast(pl.UInt64),
        pl.col("run").cast(pl.Int16),
        pl.col("emc_id").cast(pl.Int64),
    )
    frames = assignments.join(frame_index, on="frame_id", how="inner")
    if frames.height != assignments.height:
        raise ValueError(
            f"Only {frames.height}/{assignments.height} assignments matched frame_id.parquet"
        )

    runs = frames["run"].unique().sort().to_list()
    pulse_conditions = (
        scan_frame_metadata(Path(metadata_dir), runs)
        .filter(pl.col("emc_id").is_not_null())
        .select(
            pl.col("frame_id").cast(pl.UInt64),
            "pump_laser_on",
            "pump_laser_scheme",
        )
        .collect()
    )
    if pulse_conditions["frame_id"].n_unique() != pulse_conditions.height:
        raise ValueError("VDS hit metadata contain duplicate frame IDs")

    run_conditions = load_run_info(Path(run_database_file)).select(
        "run",
        "sample",
        "laser_fluence_mj_cm2",
        "delay_ps",
    )
    frames = frames.join(pulse_conditions, on="frame_id", how="left").join(
        run_conditions, on="run", how="left"
    )

    model_tsne = np.asarray(
        emcfile.read_array(iteration_dir / "loglikeli" / "cl.h5::tsne"),
        dtype=float,
    )
    if model_tsne.ndim != 2 or model_tsne.shape[1] != 2:
        raise ValueError(f"Expected model t-SNE shape (models, 2), got {model_tsne.shape}")
    if not np.all(np.isfinite(model_tsne)):
        raise ValueError("Model t-SNE contains non-finite coordinates")
    positions = pl.DataFrame(
        {
            "model_id": np.arange(len(model_tsne), dtype=np.uint32),
            "tsne_x": model_tsne[:, 0],
            "tsne_y": model_tsne[:, 1],
        }
    )
    frames = frames.join(positions, on="model_id", how="inner")
    if frames.height != assignments.height:
        raise ValueError("Some assigned model IDs are absent from the t-SNE map")
    return frames.sort("frame_id")


def add_condition_label(
    data: pl.DataFrame,
    dimensions: Sequence[str],
    *,
    include_unknown: bool = False,
) -> pl.DataFrame:
    """Add a readable condition label from pump state, delay, and/or fluence."""
    dimensions = tuple(dimensions)
    unknown = sorted(set(dimensions) - CONDITION_DIMENSIONS.keys())
    if unknown or not dimensions:
        raise ValueError(
            f"Choose one or more of {sorted(CONDITION_DIMENSIONS)}; got {dimensions}"
        )
    required = [CONDITION_DIMENSIONS[name] for name in dimensions]
    result = data if include_unknown else data.drop_nulls(required)
    labels = []
    for dimension in dimensions:
        if dimension == "pump":
            labels.append(
                pl.when(pl.col("pump_laser_on").is_null())
                .then(pl.lit("pump unknown"))
                .when(pl.col("pump_laser_on"))
                .then(pl.lit("pump ON"))
                .otherwise(pl.lit("pump OFF"))
            )
        elif dimension == "delay":
            labels.append(
                pl.when(pl.col("delay_ps").is_null())
                .then(pl.lit("delay unknown"))
                .otherwise(pl.format("{} ps", pl.col("delay_ps")))
            )
        else:
            labels.append(
                pl.when(pl.col("laser_fluence_mj_cm2").is_null())
                .then(pl.lit("fluence unknown"))
                .otherwise(
                    pl.format("{} mJ/cm²", pl.col("laser_fluence_mj_cm2"))
                )
            )
    return result.with_columns(pl.concat_str(labels, separator=" · ").alias("condition"))


def condition_model_statistics(
    data: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return per-condition model populations and a global contingency test."""
    required = {"condition", "model_id", "tsne_x", "tsne_y"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Condition data are missing columns: {sorted(missing)}")
    if data.is_empty():
        raise ValueError("No frames remain after condition filtering")

    conditions = data["condition"].unique().sort().to_list()
    models = data["model_id"].unique().sort().to_list()
    if len(conditions) < 2:
        raise ValueError("At least two populated conditions are required")
    if len(models) < 2:
        raise ValueError("At least two populated models are required")

    grouped = data.group_by("condition", "model_id").len(name="count")
    count_lookup = {
        (row["condition"], row["model_id"]): row["count"]
        for row in grouped.iter_rows(named=True)
    }
    counts = np.array(
        [[count_lookup.get((condition, model), 0) for model in models] for condition in conditions],
        dtype=np.int64,
    )
    chi2, p_value, dof, expected = chi2_contingency(counts, correction=False)
    total = int(counts.sum())
    row_totals = counts.sum(axis=1)
    column_totals = counts.sum(axis=0)
    row_fraction = row_totals / total
    column_fraction = column_totals / total
    denominator = np.sqrt(
        expected * (1 - row_fraction[:, None]) * (1 - column_fraction[None, :])
    )
    residual = np.divide(
        counts - expected,
        denominator,
        out=np.zeros_like(expected, dtype=float),
        where=denominator > 0,
    )

    # Jeffreys smoothing keeps enrichment finite for empty model-condition cells.
    n_models = len(models)
    n_conditions = len(conditions)
    conditional = (counts + 0.5) / (row_totals[:, None] + 0.5 * n_models)
    baseline = (column_totals + 0.5 * n_conditions) / (
        total + 0.5 * n_models * n_conditions
    )
    enrichment = np.log2(conditional / baseline[None, :])
    positions = (
        data.select("model_id", "tsne_x", "tsne_y")
        .unique("model_id")
        .sort("model_id")
    )
    position_lookup = {
        row["model_id"]: (row["tsne_x"], row["tsne_y"])
        for row in positions.iter_rows(named=True)
    }
    rows = []
    for condition_index, condition in enumerate(conditions):
        for model_index, model_id in enumerate(models):
            x, y = position_lookup[model_id]
            rows.append(
                {
                    "condition": condition,
                    "model_id": model_id,
                    "tsne_x": x,
                    "tsne_y": y,
                    "count": counts[condition_index, model_index],
                    "condition_frames": row_totals[condition_index],
                    "within_condition_ratio": counts[condition_index, model_index]
                    / row_totals[condition_index],
                    "overall_ratio": column_totals[model_index] / total,
                    "log2_enrichment": enrichment[condition_index, model_index],
                    "standardized_residual": residual[condition_index, model_index],
                    "expected_count": expected[condition_index, model_index],
                }
            )
    minimum_dimension = min(len(conditions) - 1, len(models) - 1)
    cramer_v = np.sqrt(chi2 / (total * minimum_dimension))
    summary = pl.DataFrame(
        {
            "patterns": [total],
            "conditions": [len(conditions)],
            "populated_models": [len(models)],
            "chi2": [chi2],
            "degrees_of_freedom": [dof],
            "p_value": [p_value],
            "cramer_v": [cramer_v],
        }
    )
    return pl.DataFrame(rows), summary


def condition_spatial_statistics(
    data: pl.DataFrame,
    bins: int = 32,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Bin pattern coordinates in 2D and test condition-dependent occupancy.

    The same rectangular bin edges are used for every condition. Empty bins are
    omitted from the contingency test so all expected counts remain positive.
    Returned residuals and p-values always use raw, unsmoothed pattern counts.
    """
    required = {"condition", "tsne_x", "tsne_y"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Condition data are missing columns: {sorted(missing)}")
    if bins < 2:
        raise ValueError("bins must be at least 2")
    if data.is_empty():
        raise ValueError("No frames remain after condition filtering")

    conditions = data["condition"].unique().sort().to_list()
    if len(conditions) < 2:
        raise ValueError("At least two populated conditions are required")
    x = data["tsne_x"].to_numpy()
    y = data["tsne_y"].to_numpy()
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("t-SNE coordinates must be finite")
    x_padding = max(np.ptp(x) * 1e-6, 1e-9)
    y_padding = max(np.ptp(y) * 1e-6, 1e-9)
    x_edges = np.linspace(x.min() - x_padding, x.max() + x_padding, bins + 1)
    y_edges = np.linspace(y.min() - y_padding, y.max() + y_padding, bins + 1)
    counts = np.stack(
        [
            np.histogram2d(
                data.filter(pl.col("condition") == condition)["tsne_x"].to_numpy(),
                data.filter(pl.col("condition") == condition)["tsne_y"].to_numpy(),
                bins=(x_edges, y_edges),
            )[0].astype(np.int64)
            for condition in conditions
        ]
    )
    occupied = counts.sum(axis=0) > 0
    contingency = counts[:, occupied]
    if contingency.shape[1] < 2:
        raise ValueError("At least two populated spatial bins are required")
    chi2, p_value, dof, expected_occupied = chi2_contingency(
        contingency, correction=False
    )
    expected = np.zeros_like(counts, dtype=float)
    expected[:, occupied] = expected_occupied
    total = int(counts.sum())
    row_totals = counts.sum(axis=(1, 2))
    bin_totals = counts.sum(axis=0)
    row_fraction = row_totals / total
    bin_fraction = bin_totals / total
    denominator = np.sqrt(
        expected
        * (1 - row_fraction[:, None, None])
        * (1 - bin_fraction[None, :, :])
    )
    residual = np.divide(
        counts - expected,
        denominator,
        out=np.zeros_like(expected),
        where=denominator > 0,
    )

    n_occupied = int(occupied.sum())
    n_conditions = len(conditions)
    conditional = (counts + 0.5) / (
        row_totals[:, None, None] + 0.5 * n_occupied
    )
    baseline = (bin_totals + 0.5 * n_conditions) / (
        total + 0.5 * n_occupied * n_conditions
    )
    enrichment = np.log2(conditional / baseline[None, :, :])

    rows = []
    for condition_index, condition in enumerate(conditions):
        for x_index, y_index in np.argwhere(occupied):
            rows.append(
                {
                    "condition": condition,
                    "bin_x": int(x_index),
                    "bin_y": int(y_index),
                    "x_left": x_edges[x_index],
                    "x_right": x_edges[x_index + 1],
                    "y_bottom": y_edges[y_index],
                    "y_top": y_edges[y_index + 1],
                    "count": counts[condition_index, x_index, y_index],
                    "condition_frames": row_totals[condition_index],
                    "within_condition_ratio": counts[condition_index, x_index, y_index]
                    / row_totals[condition_index],
                    "overall_ratio": bin_totals[x_index, y_index] / total,
                    "log2_enrichment": enrichment[condition_index, x_index, y_index],
                    "standardized_residual": residual[
                        condition_index, x_index, y_index
                    ],
                    "expected_count": expected[condition_index, x_index, y_index],
                }
            )
    minimum_dimension = min(len(conditions) - 1, n_occupied - 1)
    cramer_v = np.sqrt(chi2 / (total * minimum_dimension))
    summary = pl.DataFrame(
        {
            "patterns": [total],
            "conditions": [len(conditions)],
            "spatial_bins_per_axis": [bins],
            "occupied_spatial_bins": [n_occupied],
            "chi2": [chi2],
            "degrees_of_freedom": [dof],
            "p_value": [p_value],
            "cramer_v": [cramer_v],
        }
    )
    return pl.DataFrame(rows), summary
