"""Compatibility import for the former CLCC package location.

New code must import :mod:`spb_pipeline.clcc_emc2d`.  This shim remains because
previously generated JobHelper manifests contain the old dotted class path.
"""

from spb_pipeline.clcc_emc2d import *  # noqa: F403
