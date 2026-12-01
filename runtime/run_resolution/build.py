"""Build a versioned p010572 run resolution release."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl
from acquisition import audit_raw
from inventory import ROOT, inputs
from resolution import finish


def raw(stage: Path, workers: int = 6):
    """Build raw acquisition locators in a new staging directory."""
    if stage.resolve().parent != ROOT:
        raise ValueError(f"Use a new staging directory under {ROOT}")
    _, missing = inputs()
    stage.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(audit_raw, [(r, stage) for r in missing["run"]]))
    pl.DataFrame(
        [{"run": r, **stats} for r, stats in results], infer_schema_length=None
    ).write_csv(stage / "acquisition.csv")


def publish(stage: Path, output: Path = ROOT / "v1"):
    """Validate acquisition evidence, rebuild the canonical index and publish."""
    finish(stage, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    raw_args = sub.add_parser("raw", help=raw.__doc__)
    raw_args.add_argument("stage", type=Path)
    raw_args.add_argument("--workers", type=int, default=6)
    publish_args = sub.add_parser("publish", help=publish.__doc__)
    publish_args.add_argument("stage", type=Path)
    publish_args.add_argument("--output", type=Path, default=ROOT / "v1")
    args = parser.parse_args()
    if args.action == "raw":
        raw(args.stage, args.workers)
    else:
        publish(args.stage, args.output)
