"""Compatibility wrapper for :mod:`spb_pipeline.clcc_emc2d.workflow`."""

from spb_pipeline.clcc_emc2d import workflow as _implementation

globals().update(
    {
        name: value
        for name, value in vars(_implementation).items()
        if not name.startswith("__")
    }
)
