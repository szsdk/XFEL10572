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


def build_max_loglikeli(*df_src):
    df = pl.scan_parquet(df_src)
    g = df.group_by("hit_id").agg(
        pl.col.model_id.get(pl.col.loglikeli.arg_max()).alias(
            "model_id"
        ),  # Column index of the max value
        pl.col.loglikeli.max().alias("loglikeli"),  # Max value for each row
    )
    return g.collect()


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
    if max_loglikeli_fn.exists():
        df_src.append(max_loglikeli_fn)
    if not df_src:
        raise FileNotFoundError(f"No log-likelihood parquet files found in {output_dir}")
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
    ef.write_obj_h5(
        output_dir / "cl.h5",
        {
            "clcc": cc_d,
            "tsne": tsne,
            "pattern_tsne": tn,
            "hit_id": max_likeli["hit_id"].to_numpy(),
        },
        overwrite=True,
    )


if __name__ == "__main__":
    import fire

    fire.Fire()
    # with pl.Config(tbl_rows=100):
    #     fire.Fire(main)
