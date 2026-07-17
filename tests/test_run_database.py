from pathlib import Path

import polars as pl
import pytest

from spb_pipeline.db import build_run_info, load_run_info, runs_for_sample, write_run_info


HEADER = (
    "Run No.,Run type,Sample,Repetition Rate,Num Pulses,Transmission,"
    "Hit rates (1 = 100%),Laser On/Off scheme,Laser Fluence,Delay,"
    "Laser Wavelength,Laser Pulse Width,Laser Beam Size,He Flow Rate,"
    "CO2 Flow Rate,N2 Flow Rate,dP (psi),Comments\n"
)


def _write_source(path: Path, delay: str = "7.5 ps") -> None:
    path.write_text(
        "Beamtime run log,,,,,,,,,,,,,,,,,\n"
        + HEADER
        + f"1,Data,Sample A,1.1 MHz,120,0.5,0.1,on / off,5 mJ/cm2,{delay},"
        "800 nm,50 fs,100 um,2,3 mln/min,4 ls/min,5,first\n"
        + "2,Data,Sample B,,,,,no laser,,,,,,,,,,\n",
        encoding="utf-8",
    )


def test_build_typed_run_database(tmp_path: Path):
    source = tmp_path / "run_info.csv"
    _write_source(source)
    result = build_run_info(source)
    assert result["run"].dtype == pl.Int16
    assert result["run"].to_list() == [1, 2]
    assert result["pump_laser_scheme"].to_list() == ["ON/OFF", "NO LASER"]
    assert result["delay_ps"].to_list() == [7.5, None]
    assert result["co2_flow_mln_min"].to_list() == [3.0, None]


def test_write_load_query_and_idempotence(tmp_path: Path):
    source = tmp_path / "run_info.csv"
    output = tmp_path / "run_sample_info.parquet"
    _write_source(source)
    assert write_run_info(source, output)
    assert not write_run_info(source, output)
    assert load_run_info(output).height == 2
    assert runs_for_sample(output, "Sample A") == [1]


def test_import_rejects_unexpected_units(tmp_path: Path):
    source = tmp_path / "run_info.csv"
    _write_source(source, delay="2 ns")
    with pytest.raises(ValueError, match="Delay"):
        build_run_info(source)
