import numpy as np
import polars as pl

from spb_pipeline.analysis.clcc_conditions import (
    add_condition_label,
    condition_model_statistics,
    condition_spatial_statistics,
)


def test_condition_labels_drop_unknown_by_default():
    data = pl.DataFrame(
        {
            "pump_laser_on": [True, False, None],
            "delay_ps": [5.0, 5.0, 5.0],
        }
    )

    result = add_condition_label(data, ("pump", "delay"))

    assert result["condition"].to_list() == [
        "pump ON · 5.0 ps",
        "pump OFF · 5.0 ps",
    ]


def test_population_statistics_detect_condition_separation():
    data = pl.DataFrame(
        {
            "condition": ["A"] * 10 + ["B"] * 10,
            "model_id": [0] * 9 + [1] + [0] + [1] * 9,
            "tsne_x": [0.0] * 9 + [1.0] + [0.0] + [1.0] * 9,
            "tsne_y": [0.0] * 20,
        }
    )

    populations, summary = condition_model_statistics(data)

    assert populations.height == 4
    assert np.isclose(
        populations.filter(pl.col("condition") == "A", pl.col("model_id") == 0)[
            "within_condition_ratio"
        ][0],
        0.9,
    )
    assert summary["patterns"][0] == 20
    assert summary["cramer_v"][0] > 0.7
    assert summary["p_value"][0] < 0.001


def test_spatial_statistics_detect_hotspot_shift():
    data = pl.DataFrame(
        {
            "condition": ["A"] * 20 + ["B"] * 20,
            "tsne_x": [0.0] * 18 + [1.0] * 2 + [0.0] * 2 + [1.0] * 18,
            "tsne_y": [0.0] * 40,
        }
    )

    spatial, summary = condition_spatial_statistics(data, bins=4)

    assert summary["occupied_spatial_bins"][0] == 2
    assert summary["cramer_v"][0] > 0.7
    assert summary["p_value"][0] < 0.001
    assert spatial["count"].sum() == 40
