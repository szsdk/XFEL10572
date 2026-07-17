from pathlib import Path

import polars as pl
import pytest

from spb_pipeline.analysis.pump_probe import (
    read_run_conditions,
    summarize_condition_effects,
    summarize_run_states,
    within_run_effects,
)


def test_run_conditions_parse_beamtime_units(tmp_path: Path):
    path = tmp_path / "runs.csv"
    path.write_text(
        "title,,,,\n"
        "Run No.,Sample,Laser On/Off scheme,Laser Fluence,Delay\n"
        "1,particle,ON/OFF,5mJ/cm2,7.5 ps\n"
        "2,control,,,\n",
        encoding="utf-8",
    )
    result = read_run_conditions(path)
    assert result["delay_ps"].to_list() == [7.5, None]
    assert result["laser_fluence_mj_cm2"].to_list() == [5.0, None]


def test_run_conditions_reject_unknown_units(tmp_path: Path):
    path = tmp_path / "runs.csv"
    path.write_text(
        "Run No.,Sample,Laser On/Off scheme,Laser Fluence,Delay\n"
        "1,particle,ON/OFF,5mJ/cm2,2 ns\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Delay"):
        read_run_conditions(path)


def test_effect_is_paired_within_run():
    data = pl.DataFrame(
        {
            "run": [1, 1, 1, 1, 2, 2, 2, 2],
            "sample": ["p"] * 8,
            "pump_laser_scheme": ["ON/OFF"] * 8,
            "laser_fluence_mj_cm2": [5.0] * 8,
            "delay_ps": [2.0] * 8,
            "pump_laser_on": [False, False, True, True] * 2,
            **{
                name: [10.0, 12.0, 13.0, 15.0, 20.0, 22.0, 21.0, 23.0]
                for name in (
                    "length_nm",
                    "diameter_nm",
                    "end_diameter_nm",
                    "aspect_ratio",
                    "abs_bend_deg",
                    "abs_twist_deg",
                    "corner_truncation",
                    "volume_nm3",
                    "max_score",
                )
            },
        }
    )
    states = summarize_run_states(data)
    effects = within_run_effects(states).filter(pl.col("parameter") == "length_nm")
    assert effects["delta_on_minus_off"].to_list() == [3.0, 1.0]
    summary = summarize_condition_effects(effects)
    assert summary["runs"].item() == 2
    assert summary["median_delta"].item() == 2.0
    assert summary["positive_runs"].item() == 2
    assert summary["sign_consistent"].item()
