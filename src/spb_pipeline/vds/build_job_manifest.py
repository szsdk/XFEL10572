"""Generate a JobHelper project manifest for all eligible AGIPD runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config
from spb_pipeline.job_manifests import job_array, write_manifest

from .generate import available_runs

DEFAULT_OUTPUT = Path("jobs/vds_proc.yaml")


def eligible_runs(config: PipelineConfig, source: str) -> list[int]:
    """Return runs containing enough distinct AGIPD modules for a 1M VDS."""
    eligible = []
    for run in available_runs(config, source):
        run_dir = config.proposal_dir / source / f"r{run:04d}"
        modules = {
            int(path.name.split("AGIPD", 1)[1][:2])
            for path in run_dir.glob("*AGIPD[0-9][0-9]*.h5")
        }
        if len(modules) >= 9:
            eligible.append(run)
    return eligible


def build_manifest(
    runs: list[int],
    config_file: Path,
    config: PipelineConfig,
    max_parallel: int,
    partition: str,
    force: bool,
) -> dict:
    jobs = {}
    names = []
    for run in runs:
        name = f"vds_{run:04d}"
        names.append(name)
        jobs[name] = {
            "command": "spb_pipeline.vds.jobs.VDSJob",
            "config": {
                "run_number": run,
                "config_file": str(config_file.resolve()),
                "source": "proc",
                "force": force,
            },
            "job_preamble": {},
        }
    jobs["vds_array"] = job_array(
        names,
        config,
        max_parallel=max_parallel,
        partition=partition,
    )
    return {"jobs": jobs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-parallel", type=int)
    parser.add_argument("--partition")
    parser.add_argument("--runs", type=int, nargs="*")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    runs = args.runs or eligible_runs(config, "proc")
    if not runs:
        raise SystemExit("No eligible processed runs found")
    manifest = build_manifest(
        runs,
        args.config,
        config,
        config.slurm_max_parallel if args.max_parallel is None else args.max_parallel,
        args.partition or config.slurm_partition,
        args.force,
    )
    changed = write_manifest(args.output, manifest)
    print(f"Configured {len(runs)} runs (changed={changed})")


if __name__ == "__main__":
    main()
