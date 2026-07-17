"""Generate a JobHelper manifest for VDS metadata Parquet files."""

from __future__ import annotations

import argparse
from pathlib import Path

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config
from spb_pipeline.job_manifests import job_array, write_manifest
from spb_pipeline.runs import run_number_from_path
from .vds_metadata import find_cxi_files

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
    jobs["vds_metadata_array"] = job_array(names, config)
    return {"jobs": jobs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--runs", type=int, nargs="*")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    runs = args.runs or [
        run_number_from_path(path) for path in find_cxi_files(config.vds_dir)
    ]
    if not runs:
        raise SystemExit("No VDS CXI files found")
    manifest = build_manifest(sorted(set(runs)), args.config, config, args.force)
    changed = write_manifest(args.output, manifest)
    print(f"Configured {len(runs)} runs (changed={changed})")


if __name__ == "__main__":
    main()
