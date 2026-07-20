import numpy as np
import pytest

from spb_pipeline.reconstruction.clcc_emc2d.clcc import select_important_models


def test_important_models_keeps_two_for_dominant_assignment():
    selected = select_important_models([0.99, 0.005, 0.005], coverage=0.9)

    np.testing.assert_array_equal(selected, [0, 2])


def test_important_models_covers_requested_probability():
    selected = select_important_models([0.4, 0.3, 0.2, 0.1], coverage=0.9)

    np.testing.assert_array_equal(selected, [0, 1, 2])


@pytest.mark.parametrize("values", [[0, 0], [np.nan, 1]])
def test_important_models_rejects_invalid_total(values):
    with pytest.raises(ValueError, match="positive finite sum"):
        select_important_models(values)
