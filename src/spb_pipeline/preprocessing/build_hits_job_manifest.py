"""Generate a JobHelper manifest for REDU-flagged EMC hit export."""

from __future__ import annotations

import argparse
from pathlib import Path
import struct

import h5py

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config
from spb_pipeline.job_manifests import job_array, write_manifest
from spb_pipeline.runs import run_number_from_path
from spb_pipeline.vds.hit_flags import IS_HIT_PATH
from .vds_metadata import find_cxi_files

DEFAULT_OUTPUT = Path("jobs/through_hits.yaml")


def emc_complete(config: PipelineConfig, run: int) -> bool:
    """Return true only when both EMC headers are readable and consistent."""
    full = config.emc_dir / f"r{run:04d}.emc"
    binned = config.emc_dir / "bin4" / f"r{run:04d}.emc"
    try:
        with full.open("rb") as stream:
            full_frames, full_pixels = struct.unpack("=ii", stream.read(8))
        with binned.open("rb") as stream:
            bin_frames, bin_pixels = struct.unpack("=ii", stream.read(8))
        with h5py.File(config.vds_dir / "proc" / f"r{run:04d}_proc.cxi", "r") as vds:
            expected_frames = int(vds[IS_HIT_PATH][...].sum())
    except (FileNotFoundError, KeyError, OSError, struct.error):
        return False
    return (
        full_frames == bin_frames
        and full_frames == expected_frames
        and full_pixels == 16 * 512 * 128
        and bin_pixels == 512 * 128
        and full.stat().st_size >= 1024
        and binned.stat().st_size >= 1024
    )


def build_manifest(
    runs: list[int],
    config_file: Path,
    config: PipelineConfig,
    force: bool,
) -> dict:
    names = [f"through_hits_{run:04d}" for run in runs]
    jobs = {
        name: {
            "command": "spb_pipeline.preprocessing.jobs.ThroughHitsJob",
            "config": {
                "run_number": run,
                "config_file": str(config_file.resolve()),
                "force": force,
            },
            "job_preamble": {},
        }
        for name, run in zip(names, runs, strict=True)
    }
    jobs["through_hits_array"] = job_array(
        names,
        config,
        cpus=max(len(config.event_modules), config.save_hits_workers),
    )
    return {"jobs": jobs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--runs", type=int, nargs="*")
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace existing EMC outputs for every selected run",
    )
    parser.add_argument(
        "--include-complete",
        action="store_true",
        help="include runs whose full and binned EMC headers already validate",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    runs = args.runs or [
        run_number_from_path(path) for path in find_cxi_files(config.vds_dir)
    ]
    if not runs:
        raise SystemExit("No VDS CXI files found")
    runs = sorted(set(runs))
    if not args.include_complete:
        complete = [run for run in runs if emc_complete(config, run)]
        runs = [run for run in runs if run not in set(complete)]
        print(f"Skipped {len(complete)} complete runs")
    if not runs:
        raise SystemExit("All selected runs already have complete EMC outputs")
    manifest = build_manifest(runs, args.config, config, args.force)
    changed = write_manifest(args.output, manifest)
    print(f"Configured {len(runs)} runs (changed={changed})")


if __name__ == "__main__":
    main()
