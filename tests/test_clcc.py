import numpy as np
import pytest

from spb_pipeline.clcc_emc2d import EMC2DArgs, LogLikeliArgs
from spb_pipeline.clcc_emc2d.clcc import select_important_models
from spb_pipeline.reconstruction import clcc_emc2d as legacy_clcc_emc2d


def test_legacy_package_reexports_canonical_job_payloads():
    assert legacy_clcc_emc2d.EMC2DArgs is EMC2DArgs
    assert legacy_clcc_emc2d.LogLikeliArgs is LogLikeliArgs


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
