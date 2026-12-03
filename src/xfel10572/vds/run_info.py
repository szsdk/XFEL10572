"""Build and query the typed run/sample metadata database."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import re
import tempfile

import polars as pl

from .config import DEFAULT_CONFIG, load_config

CSV_COLUMNS = {
    "Run No.": "run",
    "Run type": "run_type",
    "Sample": "sample",
    "Repetition Rate": "repetition_rate_mhz",
    "Num Pulses": "num_pulses",
    "Transmission": "transmission",
    "Hit rates (1 = 100%)": "hit_rate",
    "Laser On/Off scheme": "pump_laser_scheme",
    "Laser Fluence": "laser_fluence_mj_cm2",
    "Delay": "delay_ps",
    "Laser Wavelength": "laser_wavelength_nm",
    "Laser Pulse Width": "laser_pulse_width_fs",
    "Laser Beam Size": "laser_beam_size",
    "He Flow Rate": "he_flow_rate",
    "CO2 Flow Rate": "co2_flow_mln_min",
    "N2 Flow Rate": "n2_flow_ls_min",
    "dP (psi)": "dp_psi",
    "Comments": "comments",
}

RUN_INFO_SCHEMA = {
    "run": pl.Int16,
    "run_type": pl.String,
    "sample": pl.String,
    "repetition_rate_mhz": pl.Float64,
    "num_pulses": pl.Int16,
    "transmission": pl.Float64,
    "hit_rate": pl.Float64,
    "pump_laser_scheme": pl.String,
    "laser_fluence_mj_cm2": pl.Float64,
    "delay_ps": pl.Float64,
    "laser_wavelength_nm": pl.Float64,
    "laser_pulse_width_fs": pl.Float64,
    "laser_beam_size": pl.String,
    "he_flow_rate": pl.Float64,
    "co2_flow_mln_min": pl.Float64,
    "n2_flow_ls_min": pl.Float64,
    "dp_psi": pl.Float64,
    "comments": pl.String,
}

_NUMBER = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"


def _nullable_text(value: str) -> str | None:
    text = value.strip()
    return text or None


def _number(value: str, unit: str = "", *, field: str) -> float | None:
    text = value.strip()
    if not text:
        return None
    match = re.fullmatch(rf"{_NUMBER}\s*{unit}", text, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"Cannot parse {field} value {value!r}")
    return float(match.group(1))


def _integer(value: str, *, field: str) -> int | None:
    parsed = _number(value, field=field)
    if parsed is None:
        return None
    if not parsed.is_integer():
        raise ValueError(f"{field} must be an integer, got {value!r}")
    return int(parsed)


def _scheme(value: str) -> str | None:
    text = " ".join(value.strip().upper().split())
    return re.sub(r"\s*/\s*", "/", text) if text else None


def _csv_records(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    header_index = next(
        (index for index, row in enumerate(rows) if "Run No." in row), None
    )
    if header_index is None:
        raise ValueError(f"No 'Run No.' header found in {path}")
    header = rows[header_index]
    missing = [column for column in CSV_COLUMNS if column not in header]
    if missing:
        raise ValueError(f"Missing run-log columns in {path}: {missing}")
    positions = {column: header.index(column) for column in CSV_COLUMNS}
    last_position = max(positions.values())
    records = []
    for row in rows[header_index + 1 :]:
        if len(row) <= last_position or not row[positions["Run No."]].strip():
            continue
        try:
            int(row[positions["Run No."]])
        except ValueError:
            continue
        records.append({column: row[position] for column, position in positions.items()})
    return records


def build_run_info(source: Path) -> pl.DataFrame:
    """Convert the spreadsheet CSV export into a normalized typed table."""
    records = []
    for raw in _csv_records(source):
        records.append(
            {
                "run": _integer(raw["Run No."], field="Run No."),
                "run_type": _nullable_text(raw["Run type"]),
                "sample": _nullable_text(raw["Sample"]),
                "repetition_rate_mhz": _number(
                    raw["Repetition Rate"], r"MHz", field="Repetition Rate"
                ),
                "num_pulses": _integer(raw["Num Pulses"], field="Num Pulses"),
                "transmission": _number(raw["Transmission"], field="Transmission"),
                "hit_rate": _number(
                    raw["Hit rates (1 = 100%)"], field="Hit rates"
                ),
                "pump_laser_scheme": _scheme(raw["Laser On/Off scheme"]),
                "laser_fluence_mj_cm2": _number(
                    raw["Laser Fluence"],
                    r"mJ\s*/\s*cm(?:\^?2|²)",
                    field="Laser Fluence",
                ),
                "delay_ps": _number(raw["Delay"], r"ps", field="Delay"),
                "laser_wavelength_nm": _number(
                    raw["Laser Wavelength"], r"nm", field="Laser Wavelength"
                ),
                "laser_pulse_width_fs": _number(
                    raw["Laser Pulse Width"], r"fs", field="Laser Pulse Width"
                ),
                "laser_beam_size": _nullable_text(raw["Laser Beam Size"]),
                "he_flow_rate": _number(raw["He Flow Rate"], field="He Flow Rate"),
                "co2_flow_mln_min": _number(
                    raw["CO2 Flow Rate"], r"mln\s*/\s*min", field="CO2 Flow Rate"
                ),
                "n2_flow_ls_min": _number(
                    raw["N2 Flow Rate"], r"ls\s*/\s*min", field="N2 Flow Rate"
                ),
                "dp_psi": _number(raw["dP (psi)"], field="dP (psi)"),
                "comments": _nullable_text(raw["Comments"]),
            }
        )
    result = pl.DataFrame(records, schema=RUN_INFO_SCHEMA).sort("run")
    if result.is_empty():
        raise ValueError(f"No run records found in {source}")
    if result["run"].null_count() or result["run"].n_unique() != result.height:
        raise ValueError(f"Run numbers in {source} must be non-null and unique")
    return result


def load_run_info(path: Path) -> pl.DataFrame:
    """Load and validate the typed run/sample metadata Parquet table."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Build the run database first: {path}")
    result = pl.read_parquet(path)
    missing = set(RUN_INFO_SCHEMA) - set(result.columns)
    if missing:
        raise ValueError(f"{path} lacks run database columns: {sorted(missing)}")
    result = result.select(*RUN_INFO_SCHEMA).cast(RUN_INFO_SCHEMA).sort("run")
    if result.is_empty():
        raise ValueError(f"Run database is empty: {path}")
    if result["run"].null_count() or result["run"].n_unique() != result.height:
        raise ValueError(f"Run numbers in {path} must be non-null and unique")
    return result


def runs_for_sample(path: Path, sample: str) -> list[int]:
    """Return exact sample-label matches from the run database."""
    return (
        load_run_info(path)
        .filter(pl.col("sample") == sample)["run"]
        .to_list()
    )


def write_run_info(source: Path, output: Path, force: bool = False) -> bool:
    """Build and atomically install the run database; return whether it changed."""
    table = build_run_info(source)
    output = Path(output)
    if output.is_file():
        current = pl.read_parquet(output)
        if current.schema == table.schema and current.equals(table, null_equal=True):
            print(f"Unchanged: {output} ({table.height} runs)")
            return False
        if not force:
            raise FileExistsError(f"{output} differs; use --force to replace it")
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=output.stem + "_", suffix=output.suffix, dir=output.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        table.write_parquet(temporary, compression="zstd")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {output} ({table.height} runs)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    source = args.source or config.run_info_file
    if source is None:
        parser.error("Pass --source or configure experiment.run_info_file")
    write_run_info(source, args.output or config.run_database_path, args.force)


if __name__ == "__main__":
    main()
