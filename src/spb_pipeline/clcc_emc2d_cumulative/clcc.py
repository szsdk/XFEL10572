"""Cumulative likelihood aggregation and common-line embedding."""

from pathlib import Path

import emcfile as ef
import numpy as np
import polars as pl
from loguru import logger
from sklearn.manifold import TSNE

from spb_pipeline.clcc_emc2d.clcc import (
    build_max_loglikeli,
    select_important_models,
)


def _previous_assignment(iteration_dir: Path) -> Path | None:
    name = iteration_dir.name
    if not name.startswith("iter"):
        raise ValueError(f"Expected an iterNNNN directory, got {iteration_dir}")
    iteration = int(name[4:])
    if iteration == 0:
        return None
    path = iteration_dir.parent / f"iter{iteration - 1:04d}" / "max_loglikeli.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"Generation {iteration} requires the previous cumulative assignment: {path}"
        )
    return path


def _registry_paths_through(registry_dir: Path, iteration: int) -> list[Path]:
    paths = []
    for path in registry_dir.glob("iter*.parquet"):
        try:
            generation = int(path.stem[4:])
        except ValueError:
            continue
        if generation <= iteration:
            paths.append(path)
    return sorted(paths)


def build_cumulative_assignment(
    current_sources: list[Path], previous: Path | None
) -> pl.DataFrame:
    """Merge new scores with the exact top-two state from prior generations."""
    if previous is None:
        return build_max_loglikeli(*current_sources)

    result = build_max_loglikeli(*current_sources, previous)
    prior = pl.read_parquet(previous)
    required = {
        "hit_id",
        "model_id",
        "second_model_id",
        "second_loglikeli",
        "models_evaluated",
    }
    if not required.issubset(prior.columns):
        # Legacy reference files did not retain exact runner-up state.
        return result

    current_counts = (
        pl.scan_parquet(current_sources)
        .group_by("hit_id")
        .agg(pl.col("model_id").n_unique().alias("_new_models_evaluated"))
        .collect()
    )
    prior_state = prior.select(
        "hit_id",
        pl.col("model_id").alias("_prior_model_id"),
        pl.col("second_model_id").alias("_prior_second_model_id"),
        pl.col("second_loglikeli").alias("_prior_second_loglikeli"),
        pl.col("models_evaluated").alias("_prior_models_evaluated"),
    )
    result = result.join(prior_state, on="hit_id", how="left").join(
        current_counts, on="hit_id", how="left"
    )
    retain_prior_runner = (
        (pl.col("model_id") == pl.col("_prior_model_id"))
        & pl.col("_prior_second_loglikeli").is_not_null()
        & (
            pl.col("second_loglikeli").is_null()
            | (
                pl.col("_prior_second_loglikeli")
                > pl.col("second_loglikeli")
            )
        )
    )
    return (
        result.with_columns(
            pl.when(retain_prior_runner)
            .then(pl.col("_prior_second_model_id"))
            .otherwise(pl.col("second_model_id"))
            .alias("second_model_id"),
            pl.when(retain_prior_runner)
            .then(pl.col("_prior_second_loglikeli"))
            .otherwise(pl.col("second_loglikeli"))
            .alias("second_loglikeli"),
            (
                pl.col("_prior_models_evaluated")
                + pl.col("_new_models_evaluated")
            ).alias("models_evaluated"),
        )
        .with_columns(
            (pl.col("loglikeli") - pl.col("second_loglikeli")).alias(
                "model_loglikeli_gap"
            )
        )
        .drop(
            "_prior_model_id",
            "_prior_second_model_id",
            "_prior_second_loglikeli",
            "_prior_models_evaluated",
            "_new_models_evaluated",
        )
    )


def main(output_dir, model_registry=None):
    """Merge new scores with prior winners, then embed every registered model."""
    from neoemc.analysis import common_line_CC

    output_dir = Path(output_dir)
    iteration_dir = output_dir.parent
    iteration = int(iteration_dir.name[4:])
    output_dir.mkdir(exist_ok=True, parents=True)
    current_sources = sorted(output_dir.glob("*.parquet"))
    if not current_sources:
        raise FileNotFoundError(f"No current likelihood outputs in {output_dir}")
    previous = _previous_assignment(iteration_dir)

    max_loglikeli_path = iteration_dir / "max_loglikeli.parquet"
    cumulative = build_cumulative_assignment(current_sources, previous)
    cumulative.write_parquet(max_loglikeli_path)

    registry_dir = (
        Path(model_registry)
        if model_registry is not None
        else iteration_dir.parent / "model_registry"
    )
    model_paths = _registry_paths_through(registry_dir, iteration)
    if not model_paths:
        raise FileNotFoundError(f"No registered model files in {registry_dir}")
    model_df = pl.read_parquet(model_paths).sort("model_id")
    model_ids = model_df["model_id"].to_numpy()
    if len(model_ids) != len(np.unique(model_ids)):
        raise ValueError("The cumulative model registry contains duplicate model IDs")

    assigned_ids = cumulative["model_id"].to_numpy()
    assignment_rows = np.searchsorted(model_ids, assigned_ids)
    valid_rows = assignment_rows < len(model_ids)
    if valid_rows.any():
        valid_rows[valid_rows] &= model_ids[assignment_rows[valid_rows]] == assigned_ids[valid_rows]
    if not valid_rows.all():
        missing = np.unique(assigned_ids[~valid_rows]).tolist()
        raise ValueError(f"Assignments reference unregistered model IDs: {missing}")

    models = model_df["model"].to_numpy(writable=True)
    models[np.isnan(models)] = 0
    counts = np.bincount(assignment_rows, minlength=len(models)).astype(float)
    importances = counts / counts.sum()
    important_rows = select_important_models(importances, coverage=0.90)
    logger.info(
        "Embedding {} cumulative models using {} important references",
        len(models),
        len(important_rows),
    )
    common_lines = common_line_CC(
        models,
        (20, 150),
        intens2=models[important_rows],
        r_samples=70,
        theta_samples=100,
        cuda=True,
        verbose=True,
    )
    finite = np.all(np.isfinite(common_lines), axis=1)
    if finite.sum() < 2:
        raise ValueError("Fewer than two registered models have finite CLCC features")
    embedding = np.full((len(models), 2), np.nan)
    embedding[finite] = TSNE(n_components=2).fit_transform(common_lines[finite])

    result = {
        "clcc": common_lines,
        "tsne": embedding,
        "registry_model_id": model_ids,
        "model_generation": model_df["generation"].to_numpy(),
        "pattern_tsne": embedding[assignment_rows],
        "hit_id": cumulative["hit_id"].to_numpy(),
    }
    for column in cumulative.columns:
        if column != "hit_id":
            result[column] = cumulative[column].to_numpy()
    ef.write_obj_h5(output_dir / "cl.h5", result, overwrite=True)
    logger.info("Wrote cumulative assignments to {}", max_loglikeli_path)


if __name__ == "__main__":
    import fire

    fire.Fire()
