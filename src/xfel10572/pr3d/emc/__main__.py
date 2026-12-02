"""Run a bounded cold-start EMC pilot on the accepted discovery-A measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from ..inputs import DEFAULT_RELEASE, InputRelease
from . import Config, Measurements
from .checkpoint import digest_file
from .runner import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="new directory name under rebuild-v1/emc/")
    parser.add_argument("--config", type=Path, default=Path("runtime/pr_assisted_3d/emc/pilot.json"))
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--background", type=float, default=0.0,
                        help="fixed detector background per unit fluence and exposure")
    args = parser.parse_args()
    release = InputRelease(args.release)
    source = release.open("discovery", "A", binning=4, radius=(40, 400))
    if not 1 <= args.frames <= source.frames.height:
        parser.error("Requested frame count exceeds available discovery A rows or is zero")
    indices = np.linspace(0, source.frames.height-1, args.frames, dtype=int)
    rows = source.frames[indices]
    photons, det, ids = source.read(rows.select("frame_id"))
    np.testing.assert_array_equal(ids, rows["frame_id"].to_numpy())
    pixels = np.flatnonzero(source.pixels)
    d = Measurements(sparse.csr_matrix(photons.tocsr()), ids, pixels, det.coor,
                     det.factor, np.full(len(pixels), args.background))
    provenance = dict(kind="fresh measured bp30", partition="discovery", stream="A",
                      input_manifest_sha256=digest_file(args.release/"manifest.json"),
                      input_release=str(args.release), source_rows=indices.tolist(),
                      run_ids=rows["run"].to_list(), radius=[40, 400], binning=4,
                      detector_sha256=release.manifest["artifacts"]["detector.h5"],
                      loader_sha256=digest_file(Path(__file__).parents[1]/"inputs.py"))
    _, _, _, path = run(args.run, d, Config(**json.loads(args.config.read_text())), provenance)
    print(path/"run.json")


if __name__ == "__main__":
    main()
