"""Generate a JobHelper manifest for VDS metadata Parquet files."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config
from .vds_metadata import find_cxi_files, parse_run

DEFAULT_OUTPUT = Path("jobs/vds_metadata.yaml")


def build_manifest(
    runs: list[int], config_file: Path, config: PipelineConfig, force: bool
) -> dict:
    names = [f"vds_meta_{run:04d}" for run in runs]
    jobs = {
        name: {
            "command": "spb_pipeline.preprocessing.jobs.VDSMetadataJob",
            "config": {
                "run_number": run,
                "config_file": str(config_file.resolve()),
                "force": force,
            },
            "job_preamble": {},
        }
        for name, run in zip(names, runs, strict=True)
    }
    jobs["vds_metadata_array"] = {
        "command": "job_helper.JobArrayArg",
        "config": {"jobs": names},
        "job_preamble": {
            "array": (
                f"0-{len(names) - 1}%{config.slurm_max_parallel}"
                if config.slurm_max_parallel > 0
                else f"0-{len(names) - 1}"
            ),
            "cpus-per-task": 1,
            "dependency": ["START"],
            "kill-on-invalid-dep": "yes",
            "mem": config.slurm_memory,
            "ntasks": 1,
            "partition": config.slurm_partition,
            "time": config.slurm_time,
        },
    }
    return {"jobs": jobs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--runs", type=int, nargs="*")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    runs = args.runs or [parse_run(path) for path in find_cxi_files(config.vds_dir)]
    if not runs:
        raise SystemExit("No VDS CXI files found")
    manifest = build_manifest(sorted(set(runs)), args.config, config, args.force)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and yaml.safe_load(args.output.read_text()) == manifest:
        print(f"Unchanged: {args.output} ({len(runs)} runs)")
        return
    if args.output.exists():
        args.output.with_suffix(args.output.suffix + ".previous").write_text(
            args.output.read_text()
        )
    args.output.write_text(yaml.safe_dump(manifest, sort_keys=False))
    print(f"Wrote {args.output} for {len(runs)} runs")


if __name__ == "__main__":
    main()
