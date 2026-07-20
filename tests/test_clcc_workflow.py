import numpy as np
import pytest

from spb_pipeline.reconstruction.clcc_workflow import _valid_reconstructed_models


def test_model_quality_ignores_structural_corner_zeros():
    side = 503
    coordinate = np.arange(side) - (side - 1) / 2
    disk = coordinate[:, None] ** 2 + coordinate[None, :] ** 2 <= ((side - 1) / 2) ** 2
    models = np.zeros((2, side, side), dtype=np.float32)
    models[0, disk] = 1
    # A model with only half of reciprocal-space support is considered collapsed.
    models[1, disk & (np.indices((side, side))[1] < side // 2)] = 1

    accepted, nonzero, disk_pixels = _valid_reconstructed_models(models)

    assert accepted.tolist() == [True, False]
    assert nonzero[0] == disk_pixels


def test_model_quality_rejects_nonfinite_values():
    models = np.ones((1, 9, 9), dtype=np.float32)
    models[0, 4, 4] = np.nan

    accepted, _, _ = _valid_reconstructed_models(models)

    assert not accepted[0]


def test_model_quality_requires_square_images():
    with pytest.raises(ValueError, match="must have shape"):
        _valid_reconstructed_models(np.ones((2, 8, 9), dtype=np.float32))
