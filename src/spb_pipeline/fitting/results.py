"""Reusable helpers for decoding structured MCMC result arrays."""

from __future__ import annotations

import numpy as np


def flatten_structured(
    array: np.ndarray, prefix: str = ""
) -> dict[str, np.ndarray]:
    """Flatten nested structured fields into named one-dimensional columns."""
    if array.dtype.names is None:
        if array.dtype.subdtype is not None:
            flat = array.reshape(len(array), -1)
            return {
                f"{prefix}{index}": flat[:, index]
                for index in range(flat.shape[1])
            }
        return {prefix.rstrip("_"): array}
    columns: dict[str, np.ndarray] = {}
    for name in array.dtype.names:
        columns.update(flatten_structured(array[name], f"{prefix}{name}_"))
    return columns
