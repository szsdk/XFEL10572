from pathlib import Path

import pytest

from spb_pipeline.runs import read_run_rows, run_number_from_path, runs_for_sample


def test_run_number_from_file_or_directory():
    assert run_number_from_path(Path("r0155")) == 155
    assert run_number_from_path(Path("r0155_proc.parquet")) == 155


def test_invalid_run_name_is_rejected():
    with pytest.raises(ValueError, match="run number"):
        run_number_from_path("metadata.parquet")


def test_variable_width_run_log(tmp_path: Path):
    path = tmp_path / "run_info.csv"
    path.write_text(
        "title,,ignored\n"
        "Run No.,Sample,Laser On/Off scheme\n"
        "1,Sample A,ON/OFF,extra,fields\n"
        "not-a-run,ignored,OFF\n"
        "2,Sample B,,extra\n",
        encoding="utf-8",
    )
    assert read_run_rows(path, ("Sample", "Laser On/Off scheme")) == [
        {"Run No.": 1, "Sample": "Sample A", "Laser On/Off scheme": "ON/OFF"},
        {"Run No.": 2, "Sample": "Sample B", "Laser On/Off scheme": ""},
    ]
    assert runs_for_sample(path, "Sample A") == [1]


def test_duplicate_runs_are_rejected(tmp_path: Path):
    path = tmp_path / "run_info.csv"
    path.write_text("Run No.,Sample\n1,A\n1,B\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate run 1"):
        read_run_rows(path, ("Sample",))
