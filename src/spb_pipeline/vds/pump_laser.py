"""Assign scheduled optical-pump states from the run log and pulse IDs.

The AGIPD pulse IDs in this beamtime advance by four.  A slash-separated run
scheme is applied to the X-ray pulse ordinal, restarting at the first pulse of
each train.  For example, ``ON/OFF/OFF`` maps pulse IDs 0, 4, 8, 12 to
ON, OFF, OFF, ON.  An absent scheme is unknown, rather than laser-off.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import polars as pl

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config

PUMP_LASER_ON_PATH = "entry_1/instrument_1/pump_laser_on"
PULSE_ID_PATH = "entry_1/pulseId"
UNKNOWN_STATE = np.int8(-1)
OFF_STATE = np.int8(0)
ON_STATE = np.int8(1)
PULSE_ID_STEP = 4
SUPPORTED_TOKENS = frozenset({"ON", "OFF"})


@dataclass(frozen=True)
class LaserScheme:
    """Normalized run-level scheme and its repeating pulse states."""

    name: str | None
    states: tuple[bool, ...] | None

    @property
    def known(self) -> bool:
        return self.states is not None


def normalize_scheme(value: str | None) -> LaserScheme:
    """Parse a run-log scheme; blank values deliberately remain unknown."""
    text = " ".join((value or "").strip().upper().split())
    if not text:
        return LaserScheme(None, None)
    if text == "NO LASER":
        return LaserScheme("NO LASER", (False,))
    tokens = tuple(part.strip() for part in text.split("/"))
    if not tokens or any(token not in SUPPORTED_TOKENS for token in tokens):
        raise ValueError(f"Unsupported Laser On/Off scheme: {value!r}")
    return LaserScheme("/".join(tokens), tuple(token == "ON" for token in tokens))


def read_run_schemes(path: Path) -> dict[int, LaserScheme]:
    """Read the malformed-width beamtime CSV using its named header row."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    header_index = next(
        (i for i, row in enumerate(rows) if "Run No." in row),
        None,
    )
    if header_index is None:
        raise ValueError(f"No 'Run No.' header found in {path}")
    header = rows[header_index]
    run_column = header.index("Run No.")
    scheme_column = header.index("Laser On/Off scheme")
    result: dict[int, LaserScheme] = {}
    for row in rows[header_index + 1 :]:
        if len(row) <= max(run_column, scheme_column) or not row[run_column].strip():
            continue
        try:
            run = int(row[run_column])
        except ValueError:
            continue
        if run in result:
            raise ValueError(f"Duplicate run {run} in {path}")
        result[run] = normalize_scheme(row[scheme_column])
    return result


def states_for_pulses(pulse_ids: np.ndarray, scheme: LaserScheme) -> np.ndarray:
    """Return int8 states: 1=scheduled ON, 0=scheduled OFF, -1=unknown."""
    pulse_ids = np.asarray(pulse_ids)
    if pulse_ids.ndim != 1 or not np.issubdtype(pulse_ids.dtype, np.integer):
        raise ValueError("pulse_ids must be a one-dimensional integer array")
    if scheme.states is None:
        return np.full(pulse_ids.shape, UNKNOWN_STATE, dtype=np.int8)
    if np.any(pulse_ids < 0) or np.any(pulse_ids % PULSE_ID_STEP != 0):
        invalid = pulse_ids[(pulse_ids < 0) | (pulse_ids % PULSE_ID_STEP != 0)][:5]
        raise ValueError(
            f"Pulse IDs must be non-negative multiples of {PULSE_ID_STEP}; got {invalid}"
        )
    pattern = np.asarray(scheme.states, dtype=np.int8)
    ordinals = pulse_ids.astype(np.uint64, copy=False) // PULSE_ID_STEP
    return pattern[ordinals % len(pattern)]


def add_pump_laser_state(cxi_path: Path, scheme: LaserScheme, replace: bool = False) -> int:
    """Add a compact pulse-state dataset to one CXI without touching virtual data."""
    with h5py.File(cxi_path, "a") as handle:
        pulse_ids = np.asarray(handle[PULSE_ID_PATH])
        states = states_for_pulses(pulse_ids, scheme)
        if PUMP_LASER_ON_PATH in handle:
            current = np.asarray(handle[PUMP_LASER_ON_PATH], dtype=np.int8)
            same_scheme = handle[PUMP_LASER_ON_PATH].attrs.get("laser_scheme", "") == (
                scheme.name or "UNKNOWN"
            )
            if np.array_equal(current, states) and same_scheme:
                return int(np.count_nonzero(states == ON_STATE))
            if not replace:
                raise FileExistsError(
                    f"{PUMP_LASER_ON_PATH} already exists with different content in {cxi_path}"
                )
            del handle[PUMP_LASER_ON_PATH]
        dataset = handle.create_dataset(
            PUMP_LASER_ON_PATH,
            data=states,
            dtype="i1",
            compression="gzip",
            shuffle=True,
        )
        dataset.attrs["laser_scheme"] = scheme.name or "UNKNOWN"
        dataset.attrs["state_values"] = "-1=unknown, 0=scheduled off, 1=scheduled on"
        dataset.attrs["pulse_id_step"] = PULSE_ID_STEP
        dataset.attrs["phase"] = "scheme[0] at pulseId=0; pattern restarts each train"
    return int(np.count_nonzero(states == ON_STATE))


def _run_from_name(path: Path) -> int:
    match = re.search(r"r(\d{4})", path.name)
    if match is None:
        raise ValueError(f"Cannot determine run number from {path}")
    return int(match.group(1))


def _state_series(states: np.ndarray) -> pl.Series:
    values = [None if state < 0 else bool(state) for state in states]
    return pl.Series("pump_laser_on", values, dtype=pl.Boolean)


def label_parquet(path: Path, scheme: LaserScheme, replace: bool = False) -> int:
    """Atomically add nullable pulse state and normalized scheme to metadata."""
    table = pl.read_parquet(path)
    columns = {"pump_laser_on", "pump_laser_scheme"}
    states = states_for_pulses(table["pulse_id"].to_numpy(), scheme)
    existing = columns & set(table.columns)
    if existing:
        if existing != columns:
            if not replace:
                raise FileExistsError(f"Only some pump-laser columns exist in {path}")
        else:
            expected_on = _state_series(states)
            expected_scheme = pl.Series(
                "pump_laser_scheme", [scheme.name] * table.height, dtype=pl.String
            )
            matches = (
                table["pump_laser_on"].equals(expected_on, null_equal=True)
                and table["pump_laser_scheme"].equals(
                    expected_scheme, null_equal=True
                )
            )
            if matches:
                return int(np.count_nonzero(states == ON_STATE))
            if not replace:
                raise FileExistsError(
                    f"Pump-laser columns exist with different content in {path}"
                )
    table = table.with_columns(
        _state_series(states),
        pl.lit(scheme.name, dtype=pl.String).alias("pump_laser_scheme"),
    )
    temporary = path.with_suffix(path.suffix + ".pump-laser.tmp")
    temporary.unlink(missing_ok=True)
    try:
        table.write_parquet(temporary, compression="zstd")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return int(np.count_nonzero(states == ON_STATE))


def label_existing(
    config: PipelineConfig,
    runs: set[int] | None = None,
    replace: bool = False,
) -> pl.DataFrame:
    """Label all selected existing CXI and Parquet products and return an audit."""
    if config.run_info_file is None:
        raise ValueError("experiment.run_info_file is required")
    schemes = read_run_schemes(config.run_info_file)
    cxi_paths = sorted((config.vds_dir / "proc").glob("r????_proc.cxi"))
    parquet_paths = sorted(config.metadata_dir.glob("r????_proc.parquet"))
    products: dict[int, dict[str, Path]] = {}
    for kind, paths in (("cxi", cxi_paths), ("parquet", parquet_paths)):
        for path in paths:
            run = _run_from_name(path)
            if runs is None or run in runs:
                products.setdefault(run, {})[kind] = path
    if not products:
        raise FileNotFoundError("No selected VDS products found")
    records = []
    for run, paths in sorted(products.items()):
        scheme = schemes.get(run, LaserScheme(None, None))
        record: dict[str, object] = {
            "run": run,
            "pump_laser_scheme": scheme.name,
            "state_known": scheme.known,
            "cxi": "missing",
            "parquet": "missing",
        }
        for kind, path in paths.items():
            count = (
                add_pump_laser_state(path, scheme, replace)
                if kind == "cxi"
                else label_parquet(path, scheme, replace)
            )
            record[kind] = "verified/labeled"
            record[f"{kind}_on_frames"] = count
        records.append(record)
        print(
            f"r{run:04d}: {scheme.name or 'UNKNOWN'}; "
            f"CXI={record['cxi']}, Parquet={record['parquet']}"
        )
    audit = pl.DataFrame(records, infer_schema_length=None)
    audit_path = config.vds_dir / "pump_laser_label_audit.csv"
    audit.write_csv(audit_path)
    print(f"Wrote audit: {audit_path}")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--runs", type=int, nargs="+")
    parser.add_argument(
        "--replace", action="store_true", help="Replace differing existing labels"
    )
    args = parser.parse_args()
    label_existing(
        load_config(args.config),
        set(args.runs) if args.runs else None,
        args.replace,
    )


if __name__ == "__main__":
    main()
