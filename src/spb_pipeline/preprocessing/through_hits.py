"""Build metadata and EMC files from the VDS REDU hit flags."""

from __future__ import annotations

import argparse
from pathlib import Path

from spb_pipeline.config import DEFAULT_CONFIG, load_config
from .save_hits import export_run
from .vds_metadata import write_run


def run_pipeline(
    config_file: Path,
    run: int,
    force: bool = False,
) -> None:
    config = load_config(config_file)
    write_run(config, run, force=True)
    export_run(config, run, force=force)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--force", action="store_true", help="replace existing EMC outputs"
    )
    args = parser.parse_args()
    run_pipeline(args.config, args.run, args.force)


if __name__ == "__main__":
    main()
