"""Build a dependent JobHelper workflow for VDS, metadata, and EMC export."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config
from spb_pipeline.vds.build_job_manifest import eligible_runs
from spb_pipeline.vds.hit_flags import redu_files

DEFAULT_OUTPUT = Path("jobs/refinement_pipeline.yaml")


def _array_spec(task_count: int, max_parallel: int) -> str:
    base = f"0-{task_count - 1}"
    return f"{base}%{max_parallel}" if max_parallel > 0 else base


def refinement_runs(config: PipelineConfig) -> list[int]:
    """Return full-detector processed runs with REDU hit-finder output."""
    runs = []
    for run in eligible_runs(config, "proc"):
        redu_files(config.proposal_dir, run)
        runs.append(run)
    return runs


def _task(
    command: str,
    run: int,
    config_file: Path,
    force: bool,
    **extra: object,
) -> dict:
    return {
        "command": command,
        "config": {
            "run_number": run,
            "config_file": str(config_file.resolve()),
            "force": force,
            **extra,
        },
        "job_preamble": {},
    }


def _array(
    jobs: list[str],
    config: PipelineConfig,
    dependency: str,
    cpus: int,
) -> dict:
    return {
        "command": "job_helper.JobArrayArg",
        "config": {"jobs": jobs},
        "job_preamble": {
            "array": _array_spec(len(jobs), config.slurm_max_parallel),
            "cpus-per-task": cpus,
            "dependency": [dependency],
            "kill-on-invalid-dep": "yes",
            "mem": config.slurm_memory,
            "ntasks": 1,
            "partition": config.slurm_partition,
            "time": config.slurm_time,
        },
    }


def build_manifest(
    runs: list[int],
    config_file: Path,
    config: PipelineConfig,
    force: bool,
    start_at: str = "vds",
) -> dict:
    """Build three run-aligned arrays with whole-stage afterok dependencies."""
    stages = ("vds", "metadata", "save-hits")
    if start_at not in stages:
        raise ValueError(f"Unknown start stage: {start_at}")
    included = stages[stages.index(start_at) :]
    jobs: dict[str, dict] = {}
    vds_names = [f"refine_vds_{run:04d}" for run in runs]
    metadata_names = [f"refine_metadata_{run:04d}" for run in runs]
    save_hits_names = [f"refine_save_hits_{run:04d}" for run in runs]
    for run, vds_name, metadata_name, save_hits_name in zip(
        runs, vds_names, metadata_names, save_hits_names, strict=True
    ):
        if "vds" in included:
            jobs[vds_name] = _task(
                "spb_pipeline.vds.jobs.VDSJob",
                run,
                config_file,
                force,
                source="proc",
            )
        if "metadata" in included:
            jobs[metadata_name] = _task(
                "spb_pipeline.preprocessing.jobs.VDSMetadataJob",
                run,
                config_file,
                force,
            )
        if "save-hits" in included:
            jobs[save_hits_name] = _task(
                "spb_pipeline.preprocessing.jobs.SaveHitsJob",
                run,
                config_file,
                force,
                workers=config.save_hits_workers,
            )
    if "vds" in included:
        jobs["refinement_vds_array"] = _array(vds_names, config, "START", 1)
    if "metadata" in included:
        dependency = "refinement_vds_array" if "vds" in included else "START"
        jobs["refinement_metadata_array"] = _array(
            metadata_names, config, dependency, 1
        )
    if "save-hits" in included:
        dependency = "refinement_metadata_array" if "metadata" in included else "START"
        jobs["refinement_save_hits_array"] = _array(
            save_hits_names,
            config,
            dependency,
            config.save_hits_workers,
        )
    return {"jobs": jobs}


def write_manifest(path: Path, manifest: dict) -> None:
    """Write a reproducible manifest, retaining the previous version if changed."""
    rendered = yaml.safe_dump(manifest, sort_keys=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        current = path.read_text()
        if current == rendered:
            print(f"Unchanged: {path}")
            return
        path.with_suffix(path.suffix + ".previous").write_text(current)
    path.write_text(rendered)
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--runs", type=int, nargs="*")
    parser.add_argument(
        "--start-at",
        choices=("vds", "metadata", "save-hits"),
        default="vds",
        help="first stage to include when resuming a validated workflow",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="atomically replace existing VDS, metadata, and EMC outputs",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    available = refinement_runs(config)
    selected = sorted(set(args.runs or available))
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise SystemExit(f"Runs are not refinement-ready: {unknown}")
    if not selected:
        raise SystemExit("No refinement-ready runs found")
    write_manifest(
        args.output,
        build_manifest(selected, args.config, config, args.force, args.start_at),
    )
    print(
        f"Configured {len(selected)} runs starting at {args.start_at} "
        f"(force={args.force})"
    )


if __name__ == "__main__":
    main()
