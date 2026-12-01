"""Read an uncalibrated AGIPD module by its run, train and pulse identity."""

from pathlib import Path

import h5py
import numpy as np
import polars as pl


def read_raw_module(release: Path, run: int, train_id: int, pulse_id: int, module: int):
    """Return one raw module image, preserving both ADC/gain planes."""
    directory = Path(release) / "raw" / f"r{run:04d}"
    spans = pl.read_parquet(directory / "trains.parquet").filter(
        (pl.col.module == module) & (pl.col.train_id == train_id)
    )
    patterns = dict(pl.read_parquet(directory / "pulses.parquet").iter_rows())
    matches = [
        (sequence, first + i)
        for sequence, first, pattern in spans.select(
            "sequence", "first", "pattern"
        ).iter_rows()
        for i, pulse in enumerate(patterns[pattern])
        if pulse == pulse_id
    ]
    if len(matches) != 1:
        raise KeyError((run, train_id, pulse_id, module))
    sequence, offset = matches[0]
    chunk = pl.read_csv(directory / "chunks.csv").filter(
        (pl.col.module == module) & (pl.col.sequence == sequence)
    )
    with h5py.File(chunk["path"].item()) as f:
        group = f[f"INSTRUMENT/SPB_DET_AGIPD1M-1/DET/{module}CH0:xtdf/image"]
        identity = tuple(
            int(np.asarray(group[k][offset]).item()) for k in ("trainId", "pulseId")
        )
        if identity != (train_id, pulse_id):
            raise ValueError(
                f"Raw source identity changed at {chunk['path'].item()} row {offset}"
            )
        return group["data"][offset]
