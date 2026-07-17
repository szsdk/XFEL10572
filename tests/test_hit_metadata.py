from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from spb_pipeline.preprocessing.vds_metadata import build_table


class HitMetadataTests(unittest.TestCase):
    def test_emc_ids_follow_is_hit_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "r0001_proc.cxi"
            with h5py.File(path, "w") as output:
                output["entry_1/trainId"] = np.array([10, 10, 10, 11])
                output["entry_1/pulseId"] = np.array([0, 4, 8, 0])
                output["entry_1/instrument_1/litpixels"] = np.zeros(
                    (4, 16), dtype=np.int32
                )
                output["entry_1/instrument_1/is_hit"] = np.array(
                    [0, 1, 0, 1], dtype=np.uint8
                )
            with h5py.File(path, "r") as source:
                table = build_table(source, run=1)
        self.assertEqual(table["is_hit"].to_list(), [False, True, False, True])
        self.assertEqual(table["emc_id"].to_list(), [None, 0, None, 1])


if __name__ == "__main__":
    unittest.main()
