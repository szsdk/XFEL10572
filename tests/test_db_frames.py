from pathlib import Path

import polars as pl
import pytest

from spb_pipeline.db import scan_frame_metadata


def test_scan_selected_frame_metadata(tmp_path: Path):
    pl.DataFrame({"run": [1], "frame_id": [10]}).write_parquet(
        tmp_path / "r0001_proc.parquet"
    )
    pl.DataFrame({"run": [2], "frame_id": [20]}).write_parquet(
        tmp_path / "r0002_proc.parquet"
    )
    result = scan_frame_metadata(tmp_path, [2]).collect()
    assert result.to_dict(as_series=False) == {"run": [2], "frame_id": [20]}


def test_scan_reports_missing_run_metadata(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="r0003_proc.parquet"):
        scan_frame_metadata(tmp_path, [3])
