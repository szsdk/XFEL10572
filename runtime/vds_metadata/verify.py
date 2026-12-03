"""Compare the run table and every frame table against a separate VDS archive."""

import argparse
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

from xfel10572.vds import scan_frame_metadata
from xfel10572.vds.config import DEFAULT_CONFIG, load_config
from xfel10572.vds.frames import find_cxi_files


def compare(actual: Path, expected: Path) -> int:
    if actual.samefile(expected):
        raise ValueError(f"{actual} and {expected} refer to the same file")
    table = pl.read_parquet(actual)
    try:
        assert_frame_equal(table, pl.read_parquet(expected), check_exact=True)
    except AssertionError as error:
        raise AssertionError(f"{actual.name}: {error}") from error
    return table.height


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    runs = compare(config.run_database_path, args.archive / "run_sample_info.parquet")
    expected = {p.name for p in args.archive.glob("r????_proc.parquet")}
    rebuilt = {p.name for p in config.metadata_dir.glob("r????_proc.parquet")}
    inputs = {p.with_suffix(".parquet").name for p in find_cxi_files(config.vds_dir)}
    if not expected or expected != rebuilt or expected != inputs:
        raise ValueError(
            f"Missing outputs: {sorted(expected - rebuilt)}; "
            f"extra outputs: {sorted(rebuilt - expected)}; "
            f"input/archive differences: {sorted(inputs ^ expected)}"
        )
    frames = sum(
        compare(config.metadata_dir / name, args.archive / name)
        for name in sorted(expected)
    )
    scan = scan_frame_metadata(config.metadata_dir)
    if scan.select(pl.len().cast(pl.UInt64)).collect().item() != frames:
        raise ValueError("Lazy frame scan returned a different total frame count")
    print(f"Matched {runs:,} run records and {frames:,} frames in {len(expected)} CXIs.")


if __name__ == "__main__":
    main()
