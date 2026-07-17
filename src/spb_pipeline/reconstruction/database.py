"""Indexed access to per-run sparse EMC files.

The on-disk index maps the stable detector ``frame_id`` to the local pattern
number (``emc_id``) in each run's EMC file.  It is deliberately independent of
one proposal: paths come from :class:`~spb_pipeline.config.PipelineConfig`.
"""

from __future__ import annotations

import argparse
from functools import cached_property, lru_cache
import os
from pathlib import Path
import tempfile

import emcfile
import numpy as np
import polars as pl

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config

BIN1_PIXELS = 16 * 512 * 128
BIN4_PIXELS = 16 * 128 * 32


def _metadata_hits(metadata_dir: Path) -> pl.DataFrame:
    paths = sorted(metadata_dir.glob("r[0-9][0-9][0-9][0-9]_proc.parquet"))
    if not paths:
        raise FileNotFoundError(f"No per-run metadata found in {metadata_dir}")
    return (
        pl.scan_parquet(paths)
        .filter(pl.col("emc_id").is_not_null())
        .select(
            pl.col("run").cast(pl.Int16),
            pl.col("emc_id").cast(pl.Int64),
            pl.col("frame_id").cast(pl.UInt64),
        )
        .sort("run", "emc_id")
        .collect()
    )


def _validate_run_files(emc_dir: Path, run: int, expected: int) -> None:
    for relative, pixels in (
        (Path(f"r{run:04d}.emc"), BIN1_PIXELS),
        (Path("bin4") / f"r{run:04d}.emc", BIN4_PIXELS),
    ):
        path = emc_dir / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        patterns = emcfile.PatternsSOneEMC(path)
        if patterns.num_data != expected:
            raise ValueError(
                f"{path} contains {patterns.num_data} patterns; metadata has {expected}"
            )
        if patterns.num_pix != pixels:
            raise ValueError(
                f"{path} contains {patterns.num_pix} pixels; expected {pixels}"
            )


def build_database(config: PipelineConfig, output: Path | None = None) -> Path:
    """Build and validate the global EMC index, replacing it atomically."""
    output = output or config.emc_dir / "db.parquet"
    frame_df = _metadata_hits(config.metadata_dir)
    if frame_df["frame_id"].n_unique() != frame_df.height:
        raise ValueError("Hit metadata contains duplicate frame_id values")
    if frame_df.select(pl.struct("run", "emc_id").n_unique()).item() != frame_df.height:
        raise ValueError("Hit metadata contains duplicate (run, emc_id) values")

    for row in frame_df.group_by("run", maintain_order=True).agg(
        count=pl.len(), minimum=pl.col("emc_id").min(), maximum=pl.col("emc_id").max()
    ).iter_rows(named=True):
        run, count = int(row["run"]), int(row["count"])
        if row["minimum"] != 0 or row["maximum"] != count - 1:
            raise ValueError(
                f"Run {run} emc_id values are not contiguous from 0 to {count - 1}"
            )
        _validate_run_files(config.emc_dir, run, count)

    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=output.stem + "_", suffix=output.suffix, dir=output.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        frame_df.write_parquet(temporary, compression="zstd")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


class EMCDatabase:
    """Random-access view across a collection of per-run EMC files."""

    def __init__(self, base_dir: Path, num_pix: int, emc_df: pl.DataFrame):
        self.base_dir = Path(base_dir)
        self.num_pix = int(num_pix)
        self.emc_df = (
            emc_df.select("run", "emc_id", "frame_id")
            .sort("run", "emc_id")
            .with_row_index("_pattern_id")
        )

    @cached_property
    def patterns(self):
        files = []
        for row in self.emc_df.group_by("run", maintain_order=True).agg(
            num_data=pl.len()
        ).iter_rows(named=True):
            files.append(
                emcfile.PatternsSOneEMC(
                    self.base_dir / f"r{int(row['run']):04d}.emc",
                    num_pix=self.num_pix,
                    num_data=int(row["num_data"]),
                )
            )
        return emcfile.file_patterns(files)

    def query(
        self, selection: pl.DataFrame | None = None, *, run: int | None = None
    ):
        if selection is not None:
            if "frame_id" in selection.columns:
                keys = ["frame_id"]
            elif {"run", "emc_id"}.issubset(selection.columns):
                keys = ["run", "emc_id"]
            else:
                raise ValueError("Selection needs frame_id or both run and emc_id")
            joined = self.emc_df.join(selection.select(keys), on=keys, how="right", maintain_order="right")
            if joined["_pattern_id"].null_count():
                raise KeyError("One or more selected patterns are absent from the EMC database")
            return self.patterns[joined["_pattern_id"].to_numpy()]
        if run is None:
            raise ValueError("Pass a selection or run")
        ids = self.emc_df.filter(pl.col("run") == run)["_pattern_id"].to_numpy()
        return self.patterns[ids]

    def __getitem__(self, item):
        return self.query(run=item) if isinstance(item, int) else self.query(item)


def open_databases(config: PipelineConfig) -> tuple[pl.DataFrame, EMCDatabase, EMCDatabase]:
    index_path = config.emc_dir / "db.parquet"
    if not index_path.is_file():
        raise FileNotFoundError(f"Build the EMC database first: {index_path}")
    frame_df = pl.read_parquet(index_path)
    return (
        frame_df,
        EMCDatabase(config.emc_dir, BIN1_PIXELS, frame_df),
        EMCDatabase(config.emc_dir / "bin4", BIN4_PIXELS, frame_df),
    )


@lru_cache(maxsize=1)
def _default_databases() -> tuple[pl.DataFrame, EMCDatabase, EMCDatabase]:
    """Compatibility bridge for imported beamtime-analysis code.

    Loading stays lazy so importing the pipeline does not require data files.
    New code should prefer :func:`open_databases` with an explicit config.
    """
    return open_databases(load_config(DEFAULT_CONFIG))


def __getattr__(name: str):
    positions = {"emc_df": 0, "bin1_db": 1, "bin4_db": 2}
    if name in positions:
        return _default_databases()[positions[name]]
    raise AttributeError(name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    path = build_database(config, args.output)
    database = pl.read_parquet(path)
    print(
        f"Wrote {path}: {database.height} patterns across "
        f"{database['run'].n_unique()} runs"
    )


if __name__ == "__main__":
    main()
