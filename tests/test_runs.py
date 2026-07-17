from pathlib import Path

import pytest

from spb_pipeline.runs import run_number_from_path


def test_run_number_from_file_or_directory():
    assert run_number_from_path(Path("r0155")) == 155
    assert run_number_from_path(Path("r0155_proc.parquet")) == 155


def test_invalid_run_name_is_rejected():
    with pytest.raises(ValueError, match="run number"):
        run_number_from_path("metadata.parquet")
