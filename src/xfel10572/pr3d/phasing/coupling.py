"""Adapter at the boundary between two consecutive CNI-155 EMC iterations."""

from dataclasses import replace

import numpy as np

from .operator import Constraints, Coupling, phase


def assist(state, *, constraints: Constraints, coupling: Coupling, seed: int,
           fill_domain, friedel_pooled: bool, direct_coverage=None):
    """Return (EMC state for next step, PR result or None).

    Pass the *completed* M-step state, and the engine's config.friedel flag.
    A pooled engine must supply its pre-pooling exposure. Preserve the last
    EMC value at sites left free by the chosen inpainting domain.
    """
    if not coupling.due(state.iteration):
        return state, None
    if friedel_pooled and direct_coverage is None:
        raise ValueError("Friedel-pooled EMC needs pre-pooling detector coverage")
    coverage = state.coverage if direct_coverage is None else direct_coverage
    result = phase(state.intensity, coverage, background=0, constraints=constraints,
                   coupling=coupling, seed=seed, fill_domain=fill_domain)
    updated = np.array(state.intensity, copy=True)
    used = result.measured | result.prior_filled
    updated[used] = result.coherent_next[used]
    if friedel_pooled:
        # Keep the engine's imposed symmetry. A direct observation takes
        # precedence over a free mate, including on the fill-domain boundary.
        mate = np.s_[::-1, ::-1, ::-1]
        one_sided = result.measured & ~result.measured[mate]
        updated[mate][one_sided] = updated[one_sided]
        if not np.allclose(updated, updated[mate], rtol=2e-6, atol=1e-12):
            raise ValueError("pooled EMC requires symmetric model and inpainting domain")
    return replace(state, intensity=updated), result
