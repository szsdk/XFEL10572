import numpy as np
import pytest

from spb_pipeline.vds.pump_laser import normalize_scheme, states_for_pulses


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ON/ON/ON", [1, 1, 1, 1, 1, 1]),
        ("ON/OFF", [1, 0, 1, 0, 1, 0]),
        ("ON/OFF/OFF", [1, 0, 0, 1, 0, 0]),
        ("OFF", [0, 0, 0, 0, 0, 0]),
        ("No laser", [0, 0, 0, 0, 0, 0]),
        ("", [-1, -1, -1, -1, -1, -1]),
    ],
)
def test_pulse_patterns(text, expected):
    pulse_ids = np.arange(0, 24, 4, dtype=np.uint64)
    assert states_for_pulses(pulse_ids, normalize_scheme(text)).tolist() == expected


def test_pattern_phase_is_independent_of_visible_vds_start():
    pulse_ids = np.array([4, 8, 12, 16], dtype=np.uint64)
    result = states_for_pulses(pulse_ids, normalize_scheme("ON/OFF/OFF"))
    assert result.tolist() == [0, 0, 1, 0]


def test_invalid_pulse_id_is_rejected():
    with pytest.raises(ValueError, match="multiples of 4"):
        states_for_pulses(np.array([2]), normalize_scheme("ON/OFF"))


def test_unsupported_scheme_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_scheme("sometimes")
