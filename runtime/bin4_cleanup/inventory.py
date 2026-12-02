"""Reconcile the log, normalized run metadata, all run files and the indexed frames."""

import json

import emcfile as ef
import numpy as np
import polars as pl
from common import (
    BEAM,
    EXPANDED,
    GEOMETRY,
    KEYS,
    LABELS,
    OUT,
    PRIOR,
    SAMPLES,
    sha,
    source,
)
from spb_pipeline.db import load_run_info, scan_frame_metadata


def inventory():
    OUT.mkdir(parents=True, exist_ok=False)
    index_path = BEAM / "emc/db.parquet"
    info_path = BEAM / "vds/run_sample_info.parquet"
    log = BEAM / "szsdk/env/assets/run_info.csv"
    paths = [index_path, info_path, GEOMETRY, PRIOR, log]
    idx = pl.read_parquet(index_path)
    assert not any(idx.null_count().row(0))
    assert (
        idx["frame_id"].n_unique() == idx.height == idx.unique(["run", "emc_id"]).height
    )
    info = load_run_info(info_path)
    files = {int(p.stem[1:]): p for p in source(0).parent.glob("r????.emc")}
    observed = sorted(set(info["run"]) | set(idx["run"]) | files.keys())
    records, frames = [], []
    indexed = idx.partition_by("run", as_dict=True)
    for run in observed:
        entry = indexed.get((run,))
        n = 0 if entry is None else entry.height
        path = files.get(run)
        on_disk = ef.file_patterns(path).shape if path else (0, 65536)
        assert on_disk == (n, 65536), (run, on_disk, n)
        if path:
            paths.append(path)
        proc = BEAM / f"vds/r{run:04d}_proc.parquet"
        records.append(
            (
                run,
                n,
                str(path) if path else None,
                proc.is_file(),
                "indexed"
                if n
                else "empty EMC file"
                if path
                else "no bin4 EMC file or index rows",
            )
        )
        if not n:
            continue
        paths.append(proc)
        meta = (
            scan_frame_metadata(BEAM / "vds", [run])
            .filter(pl.col.emc_id.is_not_null())
            .select(*KEYS, "train_id", "pulse_id", "pump_laser_on", "pulse_energy_uJ")
            .collect()
        )
        rows = entry.join(meta, on=KEYS, validate="1:1").sort("emc_id")
        assert rows.height == meta.height == n
        np.testing.assert_array_equal(rows["emc_id"], np.arange(n))
        np.testing.assert_array_equal(
            rows["frame_id"],
            (rows["train_id"].to_numpy() << 12) | rows["pulse_id"].to_numpy(),
        )
        frames.append(rows)
    inv = pl.DataFrame(
        records,
        schema=["run", "indexed", "emc_file", "has_proc", "coverage"],
        orient="row",
    ).join(info, on="run", how="left", validate="1:1")
    inv.write_csv(OUT / "runs.csv")
    rows = pl.concat(frames).join(info, on="run", how="left", validate="m:1")
    rows = rows.with_columns(
        pl.col.sample.replace_strict(
            {v: k for k, v in LABELS.items()}, default="unknown"
        ).alias("cohort")
    )
    assert rows.height == idx.height
    for name in SAMPLES:
        sel = EXPANDED / name / "selection.parquet"
        paths.append(sel)
        earlier = pl.read_parquet(sel, columns=KEYS)
        group = rows.filter(pl.col.cohort == name)
        assert (
            earlier.height == group.height
            and not group.join(earlier, on=KEYS, how="anti").height
        )
    rows.write_parquet(OUT / "index.parquet")
    (OUT / "inputs.json").write_text(
        json.dumps({str(p.resolve()): sha(p) for p in paths}, indent=2)
    )


if __name__ == "__main__":
    inventory()
