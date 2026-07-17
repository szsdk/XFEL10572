"""Canonical run identifiers and variable-width beamtime run-log parsing."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
import re

RUN_COLUMN = "Run No."
_RUN_PATTERN = re.compile(r"r(\d{4})")


def run_number_from_path(path: Path | str) -> int:
    """Extract an ``rNNNN`` run number from a file or directory name."""
    name = Path(path).name
    match = _RUN_PATTERN.search(name)
    if match is None:
        raise ValueError(f"Cannot determine run number from {name!r}")
    return int(match.group(1))


def read_run_rows(
    path: Path, columns: Iterable[str] = ()
) -> list[dict[str, int | str]]:
    """Read selected columns from a run log with title rows or extra fields.

    European XFEL run logs exported from spreadsheets may contain title rows
    before the real header and more fields in data rows than in that header.
    Columns are therefore selected by their positions in the named header
    instead of using ``csv.DictReader`` on the whole file.
    """
    selected = tuple(dict.fromkeys((RUN_COLUMN, *columns)))
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    header_index = next(
        (index for index, row in enumerate(rows) if RUN_COLUMN in row), None
    )
    if header_index is None:
        raise ValueError(f"No {RUN_COLUMN!r} header found in {path}")
    header = rows[header_index]
    missing = [column for column in selected if column not in header]
    if missing:
        raise ValueError(f"Missing run-log columns in {path}: {missing}")
    positions = {column: header.index(column) for column in selected}
    last_position = max(positions.values())

    result: list[dict[str, int | str]] = []
    seen: set[int] = set()
    for row in rows[header_index + 1 :]:
        if len(row) <= last_position or not row[positions[RUN_COLUMN]].strip():
            continue
        try:
            run = int(row[positions[RUN_COLUMN]])
        except ValueError:
            continue
        if run in seen:
            raise ValueError(f"Duplicate run {run} in {path}")
        seen.add(run)
        record: dict[str, int | str] = {RUN_COLUMN: run}
        record.update(
            {
                column: row[position].strip()
                for column, position in positions.items()
                if column != RUN_COLUMN
            }
        )
        result.append(record)
    return result


def runs_for_sample(path: Path, sample: str) -> list[int]:
    """Return runs whose run-log sample label exactly matches ``sample``."""
    return [
        int(row[RUN_COLUMN])
        for row in read_run_rows(path, ("Sample",))
        if row["Sample"] == sample
    ]
