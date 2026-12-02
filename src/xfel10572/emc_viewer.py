"""Small CPU-side readers and metadata filters for the XFEL10572 viewer."""

from functools import lru_cache

import emcfile as ef
import numpy as np
import polars as pl

from xfel10572.emc_source import BEAM, GEOMETRY, dataset_geometry


def model_pixels(root, generation, model_id):
    """Read the embedded square array from its generation of origin."""
    registry = root / "model_registry" / f"iter{generation:04d}.parquet"
    row = (
        pl.scan_parquet(registry)
        .filter(pl.col("model_id") == model_id)
        .select("model")
        .collect()
    )
    return row["model"][0].to_numpy()


def filter_options(values):
    if values.dtype.is_float():
        values = values.fill_nan(None)
    options = {"All": ("all", None)}
    if values.null_count():
        options["Unknown"] = ("unknown", None)
    for value in values.drop_nulls().unique().sort():
        options[repr(value)] = ("equals", value)
    return options


def filter_hits(rows, filters):
    predicates = []
    for name, (mode, value) in filters.items():
        column = pl.col(name)
        if mode == "unknown":
            if rows.schema[name].is_float():
                column = column.fill_nan(None)
            predicates.append(column.is_null())
        elif mode == "equals":
            predicates.append(column == value)
    return rows.filter(*predicates) if predicates else rows


@lru_cache(maxsize=2)
def _frame_geometry(inner, outer, path=GEOMETRY):
    detector = ef.detector(path)
    radius = np.linalg.norm(detector.coor, axis=1)
    keep = (detector.mask == 0) & (radius >= inner) & (radius <= outer)
    return keep, ef.detector_renderer(detector[keep])


def read_frame(row, workflow_root=None):
    """Assemble one measured bin4 pattern by its validated run-local EMC index."""
    patterns = BEAM / f"emc/bin4/r{row['run']:04d}.emc"
    digest = row.get("cleanup_geometry_sha256")
    if digest and workflow_root is None:
        raise ValueError("Cleaned frame preview requires its workflow directory")
    path = dataset_geometry(workflow_root, digest)
    if not path.is_file() or not patterns.is_file():
        return None
    inner, outer = (40, 400) if "photons_40_400" in row else (0, 350)
    keep, renderer = _frame_geometry(inner, outer, path)
    frame = ef.file_patterns(patterns)[row["emc_id"]]
    return renderer.render(frame[keep])
