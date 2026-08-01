"""Pure helpers for serializing per-pattern CLCC likelihood diagnostics."""

from __future__ import annotations

import numpy as np


def summarize_orientation_likelihood(
    marginal_loglikeli: np.ndarray,
    max_orientation: np.ndarray,
    fluence_scale: np.ndarray,
    photon_count: np.ndarray,
    orientation_count: int,
) -> dict[str, np.ndarray]:
    """Describe the best sampled in-plane orientation for one model.

    ``max_orientation`` is NeoEMC's structured ``(index, value)`` result.  Its
    value lacks the per-pattern fluence correction that is added to the
    marginal model likelihood, so the same correction is applied here before
    the two likelihoods are compared.

    Angles follow ``neoemc.inplane_quats``: orientation ``i`` is a rotation
    around the detector z axis by ``2*pi*i/orientation_count``.  They describe
    the sampled model-to-pattern rotation convention used by NeoEMC and are
    periodic modulo 2*pi.
    """
    marginal_loglikeli = np.asarray(marginal_loglikeli)
    max_orientation = np.asarray(max_orientation)
    fluence_scale = np.asarray(fluence_scale)
    photon_count = np.asarray(photon_count)
    expected_shape = marginal_loglikeli.shape
    for name, values in (
        ("max_orientation", max_orientation),
        ("fluence_scale", fluence_scale),
        ("photon_count", photon_count),
    ):
        if values.shape != expected_shape:
            raise ValueError(
                f"{name} has shape {values.shape}; expected {expected_shape}"
            )
    if orientation_count < 1:
        raise ValueError("orientation_count must be positive")
    if max_orientation.dtype.fields is None or not {
        "index",
        "value",
    }.issubset(max_orientation.dtype.fields):
        raise TypeError("max_orientation needs structured index and value fields")

    orientation_id = max_orientation["index"].astype(np.int64, copy=False)
    if np.any((orientation_id < 0) | (orientation_id >= orientation_count)):
        invalid = orientation_id[
            (orientation_id < 0) | (orientation_id >= orientation_count)
        ]
        raise ValueError(f"Invalid in-plane orientation indices: {invalid[:5]}")

    angle_rad = orientation_id * (2.0 * np.pi / orientation_count)
    with np.errstate(divide="ignore", invalid="ignore"):
        fluence_correction = photon_count * np.log(fluence_scale)
    orientation_loglikeli = max_orientation["value"] + fluence_correction

    return {
        "loglikeli": marginal_loglikeli,
        "inplane_orientation_id": orientation_id.astype(np.uint32),
        "inplane_orientation_count": np.full(
            expected_shape, orientation_count, dtype=np.uint32
        ),
        "inplane_orientation_rad": angle_rad,
        "inplane_orientation_deg": np.rad2deg(angle_rad),
        "orientation_loglikeli": orientation_loglikeli,
        "orientation_loglikeli_gap": marginal_loglikeli
        - orientation_loglikeli,
        "fluence_scale": fluence_scale,
        "photon_count": photon_count,
    }
