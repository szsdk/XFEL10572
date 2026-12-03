"""Assign scheduled optical-pump states from the run log and pulse IDs.

The AGIPD pulse IDs in this beamtime advance by four.  A slash-separated run
scheme is applied to the X-ray pulse ordinal, restarting at the first pulse of
each train.  For example, ``ON/OFF/OFF`` maps pulse IDs 0, 4, 8, 12 to
ON, OFF, OFF, ON.  An absent scheme is unknown, rather than laser-off.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .run_info import load_run_info

PUMP_LASER_ON_PATH = "entry_1/instrument_1/pump_laser_on"
UNKNOWN_STATE = np.int8(-1)
PULSE_ID_STEP = 4
SUPPORTED_TOKENS = frozenset({"ON", "OFF"})


@dataclass(frozen=True)
class LaserScheme:
    """Normalized run-level scheme and its repeating pulse states."""

    name: str | None
    states: tuple[bool, ...] | None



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
    """Load normalized schemes from the typed run metadata database."""
    return {
        run: normalize_scheme(scheme)
        for run, scheme in load_run_info(path)
        .select("run", "pump_laser_scheme")
        .iter_rows()
    }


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
