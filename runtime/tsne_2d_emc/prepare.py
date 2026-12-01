"""Build the four run-verified selections and measure radial photon retention."""

import emcfile as ef
import numpy as np
import polars as pl
from spb_pipeline.db import load_run_info, scan_frame_metadata

from xfel10572.emc_source import BEAM, GEOMETRY, RESULTS, SAMPLES


def prepare():
    index = pl.read_parquet(BEAM / "emc/db.parquet")
    assert index["frame_id"].n_unique() == index.height
    info = load_run_info(BEAM / "vds/run_sample_info.parquet")
    det = ef.detector(GEOMETRY)
    radius = np.linalg.norm(det.coor, axis=1)
    for name, sample in SAMPLES.items():
        out = RESULTS / name
        out.mkdir(parents=True, exist_ok=True)
        runs = info.filter(pl.col.sample == sample)
        selected = index.join(runs, on="run", validate="m:1")
        keys = ["run", "frame_id", "emc_id"]
        frames = (
            scan_frame_metadata(BEAM / "vds", selected["run"].unique())
            .filter(pl.col.emc_id.is_not_null())
            .select(*keys, "train_id", "pulse_id", "pump_laser_on", "pulse_energy_uJ")
            .collect()
        )
        metadata = selected.join(frames, on=keys, validate="1:1").sort("run", "emc_id")
        assert metadata.height == frames.height == selected.height
        assert np.array_equal(
            metadata["frame_id"],
            (metadata["train_id"].to_numpy() << 12) | metadata["pulse_id"].to_numpy(),
        )
        parts = []
        for rows in metadata.partition_by("run", maintain_order=True):
            run = rows["run"][0]
            raw = ef.file_patterns(BEAM / f"emc/bin4/r{run:04d}.emc")
            assert raw.shape == (rows.height, 65536)
            assert np.array_equal(rows["emc_id"], np.arange(rows.height))
            patterns = raw[:]
            counts = {
                label: patterns[:, mask].sum(axis=1)
                for label, mask in (
                    ("photons_250", (det.mask == 0) & (radius <= 250)),
                    ("photons_350", (det.mask == 0) & (radius <= 350)),
                    ("photons_all_good", det.mask == 0),
                )
            }
            parts.append(rows.with_columns(pl.Series(k, v) for k, v in counts.items()))
        metadata = pl.concat(parts)
        metadata.write_parquet(out / "indexed.parquet")
        metadata.filter(pl.col.photons_350 > 0).write_parquet(out / "selection.parquet")
        print(
            name,
            metadata.height,
            metadata.select(
                pl.col("photons_250", "photons_350", "photons_all_good").sum()
            ),
            flush=True,
        )


if __name__ == "__main__":
    prepare()
