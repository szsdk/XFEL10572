"""Audit the persisted training IDs independently of Slurm completion accounting."""

import numpy as np
import polars as pl
from prepare import BASE, ROOT

from xfel10572.emc_source import SAMPLES


def audit():
    rejected = (
        pl.read_parquet(ROOT / "excluded.parquet", columns=["frame_id"])
        .to_series()
        .to_numpy()
    )
    assert len(np.unique(rejected)) == len(rejected) == 388
    report = []
    for sample in SAMPLES:
        folder = ROOT / sample
        selected = (
            pl.read_parquet(folder / "selection.parquet", columns=["frame_id"])
            .to_series()
            .to_numpy()
        )
        allowed = np.sort(selected)
        assert np.intersect1d(allowed, rejected).size == 0
        assert np.unique(allowed).size == len(selected)
        for gen in range(5):
            n_fit = 128 if gen else 32
            total = 0
            seen = np.zeros(len(selected), dtype=bool)
            for i in range(n_fit):
                rel = (
                    f"iter{gen:04d}/patterns/{i:04d}.parquet"
                    if gen
                    else f"chunks/chunk_{i:03d}.parquet"
                )
                ids = (
                    pl.read_parquet(folder / rel, columns=["frame_id"])
                    .to_series()
                    .to_numpy()
                )
                idx = np.searchsorted(allowed, ids)
                np.testing.assert_array_equal(allowed[idx], ids)
                assert len(np.unique(ids)) == len(ids)
                if gen:
                    assert len(ids) == 8000
                else:
                    old = (
                        pl.read_parquet(BASE / sample / rel, columns=["frame_id"])
                        .to_series()
                        .to_numpy()
                    )
                    np.testing.assert_array_equal(ids, old[~np.isin(old, rejected)])
                    assert not seen[idx].any()
                seen[idx] = True
                total += len(ids)
            if not gen:
                assert seen.all() and total == len(selected)
            report.append(
                dict(
                    sample=sample,
                    generation=gen,
                    training_sets=n_fit,
                    training_rows=total,
                    distinct_retained_frames=int(seen.sum()),
                    excluded_ids_present=0,
                )
            )
    pl.DataFrame(report).write_csv(ROOT / "training-coverage.csv")


if __name__ == "__main__":
    audit()
