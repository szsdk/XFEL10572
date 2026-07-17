from __future__ import annotations

import unittest

import numpy as np

from spb_pipeline.vds.hit_flags import align_hit_flags


class AlignHitFlagsTests(unittest.TestCase):
    def test_preserves_flags_when_orders_match(self) -> None:
        train = np.array([10, 10, 11], dtype=np.uint64)
        pulse = np.array([0, 4, 0], dtype=np.uint64)
        flags = np.array([0, 1, 1], dtype=np.uint8)
        np.testing.assert_array_equal(
            align_hit_flags(train, pulse, train, pulse, flags), flags
        )

    def test_reorders_flags_by_train_and_pulse(self) -> None:
        vds_train = np.array([10, 10, 11], dtype=np.uint64)
        vds_pulse = np.array([0, 4, 0], dtype=np.uint64)
        redu_train = np.array([11, 10, 10], dtype=np.uint64)
        redu_pulse = np.array([0, 0, 4], dtype=np.uint64)
        redu_flags = np.array([1, 0, 1], dtype=np.uint8)
        np.testing.assert_array_equal(
            align_hit_flags(vds_train, vds_pulse, redu_train, redu_pulse, redu_flags),
            np.array([0, 1, 1], dtype=np.uint8),
        )

    def test_rejects_different_frames(self) -> None:
        with self.assertRaisesRegex(ValueError, "absent from the REDU"):
            align_hit_flags(
                np.array([10, 10]),
                np.array([0, 4]),
                np.array([10, 10]),
                np.array([0, 8]),
                np.array([0, 1]),
            )

    def test_allows_extra_redu_frames_missing_from_detector_vds(self) -> None:
        np.testing.assert_array_equal(
            align_hit_flags(
                np.array([10, 10]),
                np.array([0, 4]),
                np.array([9, 10, 10]),
                np.array([0, 0, 4]),
                np.array([1, 0, 1]),
            ),
            np.array([0, 1], dtype=np.uint8),
        )


if __name__ == "__main__":
    unittest.main()
