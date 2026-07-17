"""Lazy access to per-run VDS metadata tables."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import polars as pl


def scan_frame_metadata(
    metadata_dir: Path, runs: Iterable[int] | None = None
) -> pl.LazyFrame:
    """Scan selected per-run metadata files without loading detector columns."""
    metadata_dir = Path(metadata_dir)
    selected = sorted(set(runs)) if runs is not None else None
    paths = (
        [metadata_dir / f"r{run:04d}_proc.parquet" for run in selected]
        if selected is not None
        else sorted(metadata_dir.glob("r????_proc.parquet"))
    )
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing frame metadata: {missing[0]}")
    if not paths:
        raise FileNotFoundError(f"No per-run metadata found in {metadata_dir}")
    return pl.scan_parquet(paths)
