"""Profile every indexed native frame and check the correspondence to stored bin4."""

import json

import emcfile as ef
import numpy as np
import polars as pl
from common import BEAM, GEOMETRY, OUT, sha, source

from xfel10572.native_quality import contributors, inspect_native

NATIVE = GEOMETRY.with_name("det_260626_v3.h5")


def arrays(p):
    return p.ones_idx, p.multi_idx, p.place_ones, p.place_multi, p.count_multi


def native():
    mapping = contributors()
    good = ef.detector(NATIVE).mask == 0
    out = OUT / "native"
    out.mkdir(exist_ok=True)
    rows = pl.read_parquet(OUT / "index.parquet")
    hashes = {str(NATIVE): sha(NATIVE)}
    files = sorted((BEAM / "emc").glob("r????.emc"))
    assert {p.name for p in files} == {
        p.name for p in source(0).parent.glob("r????.emc")
    }
    for path in files:
        hashes[str(path)] = sha(path)
    for group in rows.partition_by("cohort"):
        cohort = group["cohort"][0]
        lit = np.zeros(len(good), dtype=np.int64)
        photons = np.zeros_like(lit)
        for g in group.partition_by("run"):
            run = g["run"][0]
            coarse = ef.file_patterns(source(run))[:]
            raw = ef.file_patterns(BEAM / "emc" / source(run).name)[:]
            assert raw.shape == (g.height, len(mapping))
            flags = inspect_native(
                *arrays(raw), *arrays(coarse), mapping, good, lit, photons
            )
            profile = pl.read_parquet(OUT / f"profile/frames{run:04d}.parquet")
            np.testing.assert_array_equal(profile["frame_id"], g["frame_id"])
            loc = np.repeat(np.arange(g.height), raw.multi)[flags]
            hit = pl.DataFrame(
                {
                    "pixel": raw.place_multi[flags],
                    "pulse": g["pulse_id"].to_numpy()[loc].astype("int16"),
                    "fold": profile["fold"].to_numpy()[loc],
                    "low": profile["low_signal"].to_numpy()[loc],
                }
            )
            hit.group_by("pixel", "pulse", "fold").agg(
                pl.len().alias("events"), pl.col.low.sum().alias("weak")
            ).with_columns(pl.lit(run, dtype=pl.Int16).alias("run")).write_parquet(
                out / f"events{run:04d}.parquet"
            )
        np.savez_compressed(out / f"{cohort}.npz", lit=lit, photons=photons)
    (out / "inputs.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    native()
