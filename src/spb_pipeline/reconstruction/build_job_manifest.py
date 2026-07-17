"""Generate a JobHelper manifest for CUDA 2D NeoEMC reconstruction."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

import emcfile
import yaml

from spb_pipeline.config import DEFAULT_CONFIG

DEFAULT_OUTPUT = Path("jobs/neoemc_2d.yaml")


def _runs_for_sample(sample: str, run_info: Path, emc_dir: Path) -> list[int]:
    """Return sample-labelled runs with a readable, non-empty bin4 EMC file."""
    lines = run_info.read_text(encoding="utf-8-sig").splitlines()
    try:
        header_index = next(i for i, line in enumerate(lines) if line.startswith("Run No."))
    except StopIteration as error:
        raise ValueError(f"Could not find the 'Run No.' header in {run_info}") from error
    rows = csv.DictReader(lines[header_index:])
    runs = []
    for row in rows:
        if row.get("Sample") != sample:
            continue
        run = int(row["Run No."])
        pattern_path = emc_dir / f"r{run:04d}.emc"
        if pattern_path.is_file() and emcfile.PatternsSOneEMC(pattern_path).num_data > 0:
            runs.append(run)
    if not runs:
        raise ValueError(f"No non-empty bin4 EMC files found for sample {sample!r}")
    return runs


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def build_manifest(
    config: Path,
    runs: list[int],
    classes: int,
    iterations: int,
    beta_start: float,
    beta_multiplier: float,
    beta_interval: int,
    result_label: str | None = None,
) -> dict:
    return {
        "jobs": {
            "neoemc_2d": {
                "command": "spb_pipeline.reconstruction.jobs.NeoEMC2DJob",
                "config": {
                    "runs": runs,
                    "config_file": str(config.resolve()),
                    "num_classes": classes,
                    "num_iterations": iterations,
                    "seed": 333,
                    "beta_start": beta_start,
                    "beta_multiplier": beta_multiplier,
                    "beta_interval": beta_interval,
                    "result_label": result_label,
                },
                "job_preamble": {
                    "cpus-per-task": 4,
                    "dependency": ["START"],
                    "kill-on-invalid-dep": "yes",
                    "mem": "64G",
                    "ntasks": 1,
                    "partition": "allgpu",
                    "constraint": "GPU,A100|V100|P100",
                    "time": "24:00:00",
                },
            }
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=int, nargs="*")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sample", help="Select all non-empty bin4 EMC files for this exact sample label.")
    parser.add_argument("--run-info", type=Path, default=Path("run_info.csv"))
    parser.add_argument("--result-label", help="Directory name below reconstruction/neoemc_2d.")
    parser.add_argument("--classes", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--beta-start", type=float, default=0.10)
    parser.add_argument("--beta-multiplier", type=float, default=1.10)
    parser.add_argument("--beta-interval", type=int, default=8)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.sample and args.runs:
        parser.error("Pass explicit runs or --sample, not both.")
    if args.sample:
        config = args.config
        # The EMC location is configuration-owned; retain the resolved path in
        # the job and only use it here to select inputs reproducibly.
        from spb_pipeline.config import load_config
        runs = _runs_for_sample(args.sample, args.run_info, load_config(config).emc_dir / "bin4")
        result_label = args.result_label or _slug(args.sample)
    elif args.runs:
        config = args.config
        runs = args.runs
        result_label = args.result_label
    else:
        parser.error("Pass one or more runs, or select a sample with --sample.")
    manifest = build_manifest(
        config, runs, args.classes, args.iterations,
        args.beta_start, args.beta_multiplier, args.beta_interval, result_label,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(manifest, sort_keys=False))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
