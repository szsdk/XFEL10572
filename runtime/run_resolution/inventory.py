"""Pinned baseline, proposal configuration and source fingerprints."""

import json
from hashlib import file_digest

import polars as pl
from acquisition import PROPOSAL
from spb_pipeline.config import load_config
from spb_pipeline.db.run_info import build_run_info, load_run_info

BEAM = PROPOSAL.joinpath("scratch").resolve()
PIPE = BEAM / "szsdk/XFEL10572"
ASSETS = BEAM / "szsdk/env/assets"
CLEAN = ASSETS / "results/bin4_cleanup/v1"
CONFIG = PIPE / "configs/p010572.toml"
CFG = load_config(CONFIG)
BASE = CFG.emc_dir / "db.parquet"
ROOT = ASSETS / "results/run_resolution"


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def inputs():
    manifest = json.loads((CLEAN / "release.json").read_text())
    for path in [BASE, CFG.run_database_path, ASSETS / "run_info.csv"]:
        assert sha(path) == manifest["input_sha256"][str(path)], path
    for name in ["runs.csv", "README.md", "index.parquet"]:
        assert sha(CLEAN / name) == manifest["artifact_sha256"][name]
    index = pl.read_parquet(BASE)
    info = load_run_info(CFG.run_database_path)
    assert info.equals(build_run_info(ASSETS / "run_info.csv"))
    assert index.height == index["frame_id"].n_unique() == 897891
    assert index.unique(["run", "emc_id"]).height == index.height
    assert not any(index.null_count().row(0))
    assert index["run"].n_unique() == 396 and info.height == 447
    missing = info.join(index.select("run").unique(), on="run", how="anti").sort("run")
    previous = pl.read_csv(CLEAN / "runs.csv").filter(pl.col.indexed == 0)
    assert missing.height == 51 and set(missing["run"]) == set(previous["run"])
    return index, missing
