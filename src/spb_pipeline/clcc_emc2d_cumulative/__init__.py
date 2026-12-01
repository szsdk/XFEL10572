"""Cumulative multi-generation 2D EMC/CLCC workflow.

The GPU worker payloads are shared with :mod:`spb_pipeline.clcc_emc2d`; this
package supplies the corrected orchestration and aggregation semantics.
"""

from spb_pipeline.clcc_emc2d import (  # noqa: F401
    DETECTOR_PIXEL_SPACE,
    EMC2DArgs,
    EXCLUDED_PIXEL,
    GOOD_PIXEL,
    HttpEMCHitIndices,
    LocalEMCHitIndices,
    LogLikeliArgs,
    ModelRange,
    PatternSelection,
    convert_detectors_to_2d,
    detector_pixel_selection,
)

__all__ = [
    "DETECTOR_PIXEL_SPACE",
    "GOOD_PIXEL",
    "EXCLUDED_PIXEL",
    "detector_pixel_selection",
    "convert_detectors_to_2d",
    "PatternSelection",
    "LocalEMCHitIndices",
    "HttpEMCHitIndices",
    "EMC2DArgs",
    "ModelRange",
    "LogLikeliArgs",
]
