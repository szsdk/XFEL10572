"""Central access to run metadata, frame metadata, and sparse EMC patterns."""

from .frames import scan_frame_metadata
from .run_info import (
    RUN_INFO_SCHEMA,
    build_run_info,
    load_run_info,
    runs_for_sample,
    write_run_info,
)

__all__ = [
    "BIN1_PIXELS",
    "BIN4_PIXELS",
    "EMCDatabase",
    "RUN_INFO_SCHEMA",
    "build_run_info",
    "build_database",
    "bin1_db",
    "bin4_db",
    "emc_df",
    "load_run_info",
    "runs_for_sample",
    "scan_frame_metadata",
    "open_databases",
    "write_run_info",
]


def __getattr__(name: str):
    """Lazily expose EMC access without loading it for run-table queries."""
    if name in {
        "BIN1_PIXELS",
        "BIN4_PIXELS",
        "EMCDatabase",
        "build_database",
        "bin1_db",
        "bin4_db",
        "emc_df",
        "open_databases",
    }:
        from . import emc

        return getattr(emc, name)
    raise AttributeError(name)
