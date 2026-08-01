import numpy as np
import polars as pl

from spb_pipeline.clcc_emc2d.clcc import build_max_loglikeli
from spb_pipeline.clcc_emc2d.likelihood_metadata import (
    summarize_orientation_likelihood,
)


def test_orientation_metadata_uses_neoemc_inplane_sampling():
    max_orientation = np.array(
        [(0, -4.0), (1, -5.0), (3, -6.0)],
        dtype=[("index", np.int32), ("value", np.float32)],
    )
    fluence = np.array([1.0, 2.0, 0.5])
    photons = np.array([10, 2, 4])
    correction = photons * np.log(fluence)
    marginal = max_orientation["value"] + correction + np.array([0.1, 0.2, 0.3])

    result = summarize_orientation_likelihood(
        marginal, max_orientation, fluence, photons, orientation_count=4
    )

    np.testing.assert_array_equal(result["inplane_orientation_id"], [0, 1, 3])
    np.testing.assert_allclose(
        result["inplane_orientation_rad"], [0.0, np.pi / 2, 3 * np.pi / 2]
    )
    np.testing.assert_allclose(result["inplane_orientation_deg"], [0.0, 90.0, 270.0])
    np.testing.assert_allclose(
        result["orientation_loglikeli"], max_orientation["value"] + correction
    )
    np.testing.assert_allclose(result["orientation_loglikeli_gap"], [0.1, 0.2, 0.3])
    np.testing.assert_array_equal(result["inplane_orientation_count"], [4, 4, 4])


def test_max_likelihood_keeps_winning_fit_and_assignment_confidence(tmp_path):
    rows = pl.DataFrame(
        {
            "hit_id": [10, 10, 10, 20, 20, 20],
            "model_id": [2, 1, 3, 1, 2, 3],
            "loglikeli": [-5.0, -2.0, -4.0, -8.0, -9.0, -7.0],
            "inplane_orientation_id": [20, 10, 30, 11, 21, 31],
            "inplane_orientation_deg": [20.0, 10.0, 30.0, 11.0, 21.0, 31.0],
            "fluence_scale": [1.2, 1.1, 1.3, 2.1, 2.2, 2.3],
            "photon_count": [100, 100, 100, 200, 200, 200],
        }
    )
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    rows[:3].write_parquet(first)
    rows[3:].write_parquet(second)

    result = build_max_loglikeli(first, second).sort("hit_id")

    assert result["model_id"].to_list() == [1, 3]
    assert result["inplane_orientation_id"].to_list() == [10, 31]
    assert result["fluence_scale"].to_list() == [1.1, 2.3]
    assert result["second_model_id"].to_list() == [3, 1]
    assert result["second_loglikeli"].to_list() == [-4.0, -8.0]
    assert result["model_loglikeli_gap"].to_list() == [2.0, 1.0]
    assert result["models_evaluated"].to_list() == [3, 3]


def test_max_likelihood_reads_legacy_files_without_orientation_columns(tmp_path):
    legacy = tmp_path / "legacy.parquet"
    pl.DataFrame(
        {"hit_id": [1, 1], "model_id": [0, 1], "loglikeli": [-2.0, -1.0]}
    ).write_parquet(legacy)

    result = build_max_loglikeli(legacy)

    assert result.to_dicts() == [
        {
            "hit_id": 1,
            "model_id": 1,
            "loglikeli": -1.0,
            "models_evaluated": 2,
            "second_model_id": 0,
            "second_loglikeli": -2.0,
            "model_loglikeli_gap": 1.0,
        }
    ]


def test_max_likelihood_harmonizes_mixed_worker_schemas(tmp_path):
    legacy = tmp_path / "legacy.parquet"
    current = tmp_path / "current.parquet"
    pl.DataFrame(
        {"hit_id": [1], "model_id": [0], "loglikeli": [-2.0]}
    ).write_parquet(legacy)
    pl.DataFrame(
        {
            "hit_id": [1],
            "model_id": [1],
            "loglikeli": [-1.0],
            "inplane_orientation_id": [7],
        }
    ).write_parquet(current)

    result = build_max_loglikeli(legacy, current)

    assert result["model_id"].to_list() == [1]
    assert result["inplane_orientation_id"].to_list() == [7]
