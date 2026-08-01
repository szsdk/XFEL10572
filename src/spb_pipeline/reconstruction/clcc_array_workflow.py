"""Compatibility wrapper for :mod:`spb_pipeline.clcc_emc2d.array_workflow`."""

from spb_pipeline.clcc_emc2d import array_workflow as _implementation

globals().update(
    {
        name: value
        for name, value in vars(_implementation).items()
        if not name.startswith("__")
    }
)
