"""Adapter at the boundary between two consecutive CNI-155 EMC iterations."""

from dataclasses import replace

import numpy as np

from .operator import Constraints, Coupling, phase


def assist(state, *, constraints: Constraints, coupling: Coupling, seed: int,
           fill_domain, friedel_pooled: bool, direct_coverage=None):
    """Return (EMC state for next step, PR result or None).

    Pass the *completed* M-step state, and the engine's config.friedel flag.
    Pooled runs need pre-pooling exposure from State.direct_coverage or the
    explicit argument. Sites left free keep their incoming coherent estimate.
    """
    if not coupling.due(state.iteration):
        return state, None
    if direct_coverage is None:
        direct_coverage = getattr(state, "direct_coverage", None)
    if friedel_pooled and direct_coverage is None:
        raise ValueError("Friedel-pooled EMC needs pre-pooling detector coverage")
    coverage = state.coverage if direct_coverage is None else direct_coverage
    result = phase(state.intensity, coverage, background=0, constraints=constraints,
                   coupling=coupling, seed=seed, fill_domain=fill_domain)
    updated = np.array(state.intensity, copy=True)
    used = result.measured | result.prior_filled
    updated[used] = result.coherent_next[used]
    if friedel_pooled:
        # A direct observation takes precedence over an unobserved mate,
        # including across the inpainting boundary. Average numerical FFT
        # roundoff across pairs measured on both sides.
        mate = np.s_[::-1, ::-1, ::-1]
        if fill_domain is not None and not np.array_equal(fill_domain, np.asarray(fill_domain)[mate]):
            raise ValueError("pooled EMC requires a symmetric inpainting domain")
        result.friedel_filled = ~result.measured & result.measured[mate]
        updated[result.friedel_filled] = updated[mate][result.friedel_filled]
        updated = (updated + updated[mate]) / 2
        result.prior_filled &= ~result.friedel_filled
        result.diagnostics.update(
            friedel_filled_sites=int(result.friedel_filled.sum()),
            prior_filled_sites=int(result.prior_filled.sum()),
            unfilled_sites=int((~result.measured & ~result.prior_filled & ~result.friedel_filled).sum()),
        )
    result.coherent_next = updated
    return replace(state, intensity=updated), result
