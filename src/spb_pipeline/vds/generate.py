"""Create experiment-independent CXI virtual datasets."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import h5py

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config
from .hit_flags import add_hit_flags
from .pump_laser import add_pump_laser_state, read_run_schemes

DATA_PATH = "entry_1/instrument_1/detector_1/data"
LITPIXELS_PATH = "entry_1/instrument_1/litpixels"


def run_number(path: Path) -> int:
    match = re.fullmatch(r"r(\d{4})", path.name)
    if match is None:
        raise ValueError(f"Invalid run directory name: {path.name}")
    return int(match.group(1))


def available_runs(config: PipelineConfig, source: str) -> list[int]:
    return [
        run_number(p)
        for p in sorted((config.proposal_dir / source).glob("r[0-9][0-9][0-9][0-9]"))
    ]


def inspect_existing(path: Path) -> str:
    try:
        with h5py.File(path, "r") as handle:
            data = handle[DATA_PATH]
            return f"shape={data.shape}, dtype={data.dtype}, virtual={data.is_virtual}"
    except Exception as exc:
        return f"unreadable ({exc})"


def add_litpixels(path: Path) -> None:
    with h5py.File(path, "a") as target:
        if LITPIXELS_PATH in target:
            return
        data = target[DATA_PATH]
        layout = h5py.VirtualLayout(shape=data.shape[:2], dtype="int64")
        for mapping in data.virtual_sources():
            source_dataset = (
                "/".join(mapping.dset_name.split("/")[:5]) + "/litpx/litPixels"
            )
            source_bounds = mapping.src_space.get_select_bounds()
            target_bounds = mapping.vspace.get_select_bounds()
            source_file = Path(mapping.file_name)
            with h5py.File(source_file, "r") as source:
                if source_dataset not in source:
                    raise KeyError(f"{source_dataset} not found in {source_file}")
                virtual_source = h5py.VirtualSource(source[source_dataset])
                layout[
                    target_bounds[0][0] : target_bounds[1][0], target_bounds[0][1]
                ] = virtual_source[source_bounds[0][0] : source_bounds[1][0]]
        target.create_virtual_dataset(LITPIXELS_PATH, layout, fillvalue=-1)


def generate(config: PipelineConfig, run: int, source: str, force: bool) -> Path:
    source_dir = config.proposal_dir / source / f"r{run:04d}"
    if not source_dir.is_dir():
        raise FileNotFoundError(source_dir)
    output_dir = config.vds_dir / source
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"r{run:04d}_{source}.cxi"
    if output.exists() and not force:
        print(f"Skipping {output}: {inspect_existing(output)}")
        return output
    temporary = output.with_name(f"{output.stem}.tmp{output.suffix}")
    temporary.unlink(missing_ok=True)
    try:
        subprocess.run(
            ["extra-data-make-virtual-cxi", str(source_dir), "-o", str(temporary)],
            check=True,
        )
        if source == "proc":
            add_litpixels(temporary)
            hits = add_hit_flags(temporary, config.proposal_dir, run)
            print(f"Aligned {hits} REDU hits for run {run}")
            if config.run_info_file is not None:
                scheme = read_run_schemes(config.run_info_file).get(run)
                if scheme is None:
                    raise KeyError(f"Run {run} is absent from {config.run_info_file}")
                pump_frames = add_pump_laser_state(temporary, scheme)
                print(
                    f"Labeled {pump_frames} scheduled pump-on frames "
                    f"using {scheme.name or 'UNKNOWN'}"
                )
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", type=int, nargs="*", help="Run numbers; default is every available run"
    )
    parser.add_argument("--source", choices=("proc", "raw"), default="proc")
    parser.add_argument(
        "--force", action="store_true", help="Replace existing files after inspection"
    )
    parser.add_argument(
        "--list", action="store_true", help="List available runs without generating"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    runs = available_runs(config, args.source)
    if args.list:
        print(" ".join(f"{run:04d}" for run in runs))
        return
    selected = args.runs or runs
    unknown = sorted(set(selected) - set(runs))
    if unknown:
        sys.exit(f"Runs not present in {args.source}: {unknown}")
    for run in selected:
        output = generate(config, run, args.source, args.force)
        print(f"Ready: {output} ({inspect_existing(output)})")


if __name__ == "__main__":
    main()
