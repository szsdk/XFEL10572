from pathlib import Path

import emcfile as ef
import numpy as np
import polars as pl
from loguru import logger

# from rich.logging import RichHandler
from sklearn.manifold import TSNE


def select_important_models(importances, coverage=0.90, min_models=2):
    """Select reference models covering the requested assignment probability.

    At least two references are retained because scikit-learn's default t-SNE
    initialization uses a two-component PCA.  A highly concentrated assignment
    distribution can otherwise produce a one-column CLCC feature matrix.
    """
    importances = np.asarray(importances, dtype=float)
    if importances.ndim != 1 or importances.size < min_models:
        raise ValueError(f"Need at least {min_models} model importances")
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    total = importances.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Model importances must have a positive finite sum")

    order = np.argsort(importances)[::-1]
    cumulative = np.cumsum(importances[order] / total)
    count = np.searchsorted(cumulative, coverage, side="left") + 1
    count = max(min_models, count)
    return np.sort(order[:count])


FINAL_ASSIGNMENT_COLUMNS = {
    "second_model_id",
    "second_loglikeli",
    "model_loglikeli_gap",
    "models_evaluated",
}


def _scan_likelihood_sources(paths):
    """Scan old and new likelihood parquet schemas as one lazy table."""
    schema = {}
    for path in paths:
        schema.update(pl.read_parquet_schema(path))
    source_columns = [
        column for column in schema if column not in FINAL_ASSIGNMENT_COLUMNS
    ]
    required = {"hit_id", "model_id", "loglikeli"}
    if not required.issubset(source_columns):
        raise ValueError(
            f"Likelihood parquet files lack columns: {sorted(required - set(source_columns))}"
        )
    return pl.scan_parquet(
        paths,
        schema={column: schema[column] for column in source_columns},
        missing_columns="insert",
        extra_columns="ignore",
    )


def build_max_loglikeli(*df_src):
    """Select a coherent best-fit row and retain assignment diagnostics."""
    df = _scan_likelihood_sources(df_src)
    columns = df.collect_schema().names()
    fitted_columns = [
        column for column in columns if column not in {"hit_id", "model_id", "loglikeli"}
    ]
    ranking = [pl.col("loglikeli"), pl.col("model_id")]
    ranked_model_ids = pl.col("model_id").sort_by(
        ranking, descending=[True, False]
    )
    ranked_loglikeli = pl.col("loglikeli").sort_by(
        ranking, descending=[True, False]
    )
    result = (
        df.group_by("hit_id")
        .agg(
            ranked_model_ids.first().alias("model_id"),
            ranked_loglikeli.first().alias("loglikeli"),
            *[
                pl.col(column)
                .sort_by(ranking, descending=[True, False])
                .first()
                .alias(column)
                for column in fitted_columns
            ],
            ranked_model_ids.head(2).alias("_ranked_model_ids"),
            ranked_loglikeli.head(2).alias("_ranked_loglikeli"),
            pl.col("model_id").n_unique().alias("models_evaluated"),
        )
        .with_columns(
            pl.col("_ranked_model_ids")
            .list.get(1, null_on_oob=True)
            .alias("second_model_id"),
            pl.col("_ranked_loglikeli")
            .list.get(1, null_on_oob=True)
            .alias("second_loglikeli"),
        )
        .with_columns(
            (pl.col("loglikeli") - pl.col("second_loglikeli")).alias(
                "model_loglikeli_gap"
            )
        )
        .drop("_ranked_model_ids", "_ranked_loglikeli")
        .sort("hit_id")
    )
    return result.collect()


def main(output_dir, model_dir=None):
    from neoemc.analysis import common_line_CC

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    root_dir = output_dir.parent
    thres_p = 0.90
    max_loglikeli_fn = root_dir / "max_loglikeli.parquet"
    df_src = [
        p
        for p in output_dir.glob("*.parquet")
        if p.name != "max_loglikeli.parquet"
    ]
    if not df_src:
        if max_loglikeli_fn.exists():
            df_src = [max_loglikeli_fn]
        else:
            raise FileNotFoundError(
                f"No log-likelihood parquet files found in {output_dir}"
            )
    build_max_loglikeli(*df_src).write_parquet(max_loglikeli_fn)

    # result_dir = Path("iter0000")
    # model_df = pl.read_parquet(list((result_dir / "models").glob("*.parquet"))).sort(
    #     "model_id"
    # )
    #
    model_dir = Path(model_dir) if model_dir is not None else root_dir / "models"
    model_fns = sorted(model_dir.glob("*.parquet"))
    if not model_fns:
        raise FileNotFoundError(f"No model parquet files found in {model_dir}")
    model_df = pl.read_parquet(model_fns).sort("model_id")

    max_likeli = pl.read_parquet(max_loglikeli_fn)
    models = model_df["model"].to_numpy(writable=True)
    models[np.isnan(models)] = 0

    ms, cs = np.unique(
        max_likeli["model_id"].to_numpy(), return_counts=True
    )  # models, counts
    mis = np.zeros(models.shape[0])  # model importences
    mis[ms] = cs / cs.sum()

    ims = select_important_models(mis, thres_p)
    logger.info("number of feature models: {}", len(ims))
    cc_d = common_line_CC(
        models,
        (20, 150),
        intens2=models[ims],
        r_samples=70,
        theta_samples=100,
        cuda=True,
        verbose=True,
        # metric="min",
    )
    print(cc_d.shape)
    idx = np.all(np.isfinite(cc_d), axis=1)
    logger.info(np.sum(idx))
    # ef.write_array(output / "clcc", cc_d, overwrite=True)

    X_embedded = TSNE(n_components=2)
    # print(np.where(~np.isfinite(cc_d)))
    tsne = np.full((len(idx), 2), np.nan)
    tsne[idx] = X_embedded.fit_transform(cc_d[idx])

    tn = tsne[max_likeli["model_id"].to_numpy(), :]
    clcc_output = {
        "clcc": cc_d,
        "tsne": tsne,
        "pattern_tsne": tn,
        "hit_id": max_likeli["hit_id"].to_numpy(),
    }
    for column in (
        "model_id",
        "loglikeli",
        "inplane_orientation_id",
        "inplane_orientation_count",
        "inplane_orientation_rad",
        "inplane_orientation_deg",
        "orientation_loglikeli",
        "orientation_loglikeli_gap",
        "likelihood_beta",
        "fluence_scale",
        "photon_count",
        "second_model_id",
        "second_loglikeli",
        "model_loglikeli_gap",
        "models_evaluated",
    ):
        if column in max_likeli.columns:
            clcc_output[column] = max_likeli[column].to_numpy()
    ef.write_obj_h5(output_dir / "cl.h5", clcc_output, overwrite=True)


if __name__ == "__main__":
    import fire

    fire.Fire()
    # with pl.Config(tbl_rows=100):
    #     fire.Fire(main)
