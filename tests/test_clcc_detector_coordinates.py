from unittest.mock import patch
from typing import get_args

import pytest
from pydantic import ValidationError

from spb_pipeline.reconstruction.clcc_emc2d import (
    DETECTOR_PIXEL_SPACE,
    EMC2DArgs,
    LogLikeliArgs,
    convert_detectors_to_2d,
)


def likelihood_args(**overrides):
    values = {
        "detector_fn": "detector.h5",
        "pattern_fn": {
            "patterns": {"frame_ids_fn": "frames.parquet"},
        },
        "output_fn": "likelihood.parquet",
        "model_files_glob": "models/*.parquet",
        "models": [0],
    }
    values.update(overrides)
    return LogLikeliArgs.model_validate(values)


def test_clcc_stages_share_real_space_detector_coordinates():
    detectors = [(object(), object()), (object(), object())]

    with patch(
        "spb_pipeline.reconstruction.clcc_emc2d.ef.get_2ddet"
    ) as get_2ddet:
        result = convert_detectors_to_2d(detectors)

    assert result is detectors
    assert DETECTOR_PIXEL_SPACE == "real"
    assert get_2ddet.call_count == 2
    for call, (_, detector) in zip(get_2ddet.call_args_list, detectors):
        assert call.args == (detector,)
        assert call.kwargs == {"pixel_space": "real", "inplace": True}


def test_job_arguments_reject_a_coordinate_space_mismatch():
    assert get_args(EMC2DArgs.model_fields["pixel_space"].annotation) == ("real",)
    assert get_args(LogLikeliArgs.model_fields["pixel_space"].annotation) == ("real",)


def test_likelihood_numerical_defaults_preserve_existing_workflow():
    args = likelihood_args()

    assert args.minimum_detector_radius == 15.0
    assert args.maximum_detector_radius == 250.0
    assert args.inplane_rotations == 367
    assert args.beta == 1.0
    assert args.parquet_compression_level == 9


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"minimum_detector_radius": -1}, "greater than or equal to 0"),
        (
            {"minimum_detector_radius": 20, "maximum_detector_radius": 20},
            "minimum_detector_radius must be smaller",
        ),
        ({"inplane_rotations": 0}, "greater than or equal to 1"),
        ({"beta": 0}, "greater than 0"),
        ({"parquet_compression_level": 23}, "less than or equal to 22"),
    ],
)
def test_likelihood_numerical_configuration_is_validated(values, message):
    with pytest.raises(ValidationError, match=message):
        likelihood_args(**values)


def test_likelihood_detector_radius_cutoffs_can_be_disabled():
    args = likelihood_args(
        minimum_detector_radius=None,
        maximum_detector_radius=None,
    )

    assert args.minimum_detector_radius is None
    assert args.maximum_detector_radius is None
