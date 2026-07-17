import numpy as np

from spb_pipeline.fitting.results import flatten_structured


def test_flatten_nested_structured_array():
    dtype = np.dtype(
        [
            ("particle", [("length", "f8"), ("rotation", "f8", (2,))]),
            ("score", "f8"),
        ]
    )
    values = np.zeros(2, dtype=dtype)
    values["particle"]["length"] = [1.0, 2.0]
    values["particle"]["rotation"] = [[3.0, 4.0], [5.0, 6.0]]
    values["score"] = [7.0, 8.0]

    flattened = flatten_structured(values)

    assert set(flattened) == {
        "particle_length",
        "particle_rotation",
        "score",
    }
    assert flattened["particle_length"].tolist() == [1.0, 2.0]
    assert flattened["particle_rotation"].tolist() == [[3.0, 4.0], [5.0, 6.0]]
