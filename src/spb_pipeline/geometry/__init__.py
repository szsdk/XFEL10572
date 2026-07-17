"""Reusable particle geometry independent of fitting and visualization UIs."""

from .bipyramid import (
    ParametricBipyramid,
    clear_topology_cache,
    topology_cache_info,
)

__all__ = [
    "ParametricBipyramid",
    "clear_topology_cache",
    "topology_cache_info",
]
