"""Canonical run identifiers used in filenames and directory names."""

from __future__ import annotations

from pathlib import Path
import re

_RUN_PATTERN = re.compile(r"r(\d{4})")


def run_number_from_path(path: Path | str) -> int:
    """Extract an ``rNNNN`` run number from a file or directory name."""
    name = Path(path).name
    match = _RUN_PATTERN.search(name)
    if match is None:
        raise ValueError(f"Cannot determine run number from {name!r}")
    return int(match.group(1))
