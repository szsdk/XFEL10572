"""Run the viewer graph and check its selections against frozen beamtime outputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import h5py
import numpy as np
import polars as pl
from viewer import (
    app,
    discover_generations,
    export_assignments,
    select_assignments,
)

from xfel10572.emc_source import RESULTS
from xfel10572.emc_viewer import filter_hits, filter_options


class Box:
    def __init__(self, lower, upper):
        self.lower, self.upper = lower, upper

    def get_mask(self, x, y):
        xy = np.column_stack((x, y))
        return ((xy >= self.lower) & (xy <= self.upper)).all(axis=1)


def check_generation(root, g, n_hits, final_occupied, expected_models=None):
    stage = root / f"iter{g:04d}"
    registry = pl.read_parquet(root / "model_registry" / f"{stage.name}.parquet")
    # Inspect the last new image in a generation, including a zero-hit winner set.
    occupancy = pl.read_csv(stage / "occupancy.csv")
    empty = occupancy.filter(pl.col("len") == 0)
    mid = int(empty["model_id"][0] if len(empty) else registry["model_id"][-1])
    _, defs = app.run(
        defs={
            "workflow_root": root,
            "generation_picker": SimpleNamespace(value=g),
            "model_picker": SimpleNamespace(value=mid),
            "image_power": SimpleNamespace(value=0.2),
        }
    )
    models, xy, rows = (
        defs[k] for k in ("models", "model_coordinates", "selected_rows")
    )
    ids = models["model_id"].to_numpy()
    np.testing.assert_array_equal(ids, occupancy.sort("model_id")["model_id"])
    assert len(models) == (
        256 + g * 512 if expected_models is None else expected_models
    )
    assert len(rows) == n_hits and len(defs["metadata"]) == n_hits
    assert rows["hit_id"].equals(
        pl.read_parquet(root / "selection.parquet", columns=["frame_id"])[
            "frame_id"
        ].sort()
    )
    assert (
        len(defs["model_hits"])
        == occupancy.filter(pl.col.model_id == mid)["len"].item()
    )
    if g == 4:
        assert rows["model_id"].n_unique() == final_occupied
    origin = defs["image_generation"]
    image = (
        pl.read_parquet(root / "model_registry" / f"iter{origin:04d}.parquet")
        .filter(pl.col.model_id == mid)["model"][0]
        .to_numpy()
    )
    assert image.shape == (163, 163)
    np.testing.assert_array_equal(image, defs["model_image"])

    # Check every inherited coordinate, then select around the first hit's winner.
    with h5py.File(stage / "loglikeli/cl.h5") as h:
        hit_xy = h["pattern_tsne"][:]
        np.testing.assert_array_equal(
            hit_xy, xy[np.searchsorted(ids, rows["model_id"])]
        )
        center = hit_xy[0]
        box = Box(center - 0.1, center + 0.1)
        selected, subset = select_assignments(rows, ids, xy, box)
        assert rows["model_id"][0] in selected and len(subset)
        np.testing.assert_array_equal(
            subset["hit_id"], h["hit_id"][:][box.get_mask(*hit_xy.T)]
        )
    print(
        root.name,
        stage.name,
        len(rows),
        len(models),
        "image",
        mid,
        "ROI hits",
        len(subset),
        flush=True,
    )
    return subset


def check_edge_cases(subset):
    ids = np.array([4, 17, 91])
    coords = np.array([[0, 0], [1, 1], [np.nan, 0]])
    rows = pl.DataFrame({"model_id": [17, 91], "hit_id": [101, 209]})
    assert select_assignments(rows, ids, coords)[0] == [4, 17, 91]
    selected, hits = select_assignments(rows, ids, coords, Box(-1, 2))
    assert selected == [4, 17] and hits["hit_id"].to_list() == [101]
    assert select_assignments(rows, ids, coords, Box(3, 4))[1].is_empty()
    values = pl.Series("delay_ps", [None, float("nan"), 2.0])
    options = filter_options(values)
    assert len(filter_hits(values.to_frame(), {"delay_ps": options["Unknown"]})) == 2

    output_dir = Path("assets/results/tsne_2d_emc_viewer")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Slurm runs from a code snapshot inside assets. Use its resolved parent
    # for the forbidden path so this check is independent of the working directory.
    outside = Path("assets").resolve().parent / "outside-viewer-test.parquet"
    with TemporaryDirectory(dir=output_dir) as tmp:
        target = Path(tmp) / "rows.parquet"
        export_assignments(subset.reverse(), target)
        assert pl.read_parquet(target).equals(subset)
        try:
            export_assignments(subset.head(1), target)
        except FileExistsError:
            assert pl.read_parquet(target).equals(subset)
        else:
            raise AssertionError("Overwrote an existing export")
        id_file = export_assignments(subset, Path(tmp) / "ids.parquet", "frame_id")
        assert pl.read_parquet(id_file).equals(
            subset.select(pl.col.hit_id.alias("frame_id"))
        )
        for invalid_rows, path in [
            (subset.clear(), Path(tmp) / "empty.parquet"),
            (subset, outside),
        ]:
            try:
                export_assignments(invalid_rows, path)
            except ValueError:
                pass
            else:
                raise AssertionError("Accepted invalid export")


if __name__ == "__main__":
    for key, n_hits, occupied in [
        ("bp20", 94060, 2240),
        ("bp30", 155973, 2292),
        ("rods", 432696, 2303),
        ("spheres", 207409, 2301),
    ]:
        root = RESULTS / "expanded-r40-400" / key
        assert [p.name for p in discover_generations(root)] == [
            f"iter{i:04d}" for i in range(5)
        ]
        for generation in range(5):
            subset = check_generation(root, generation, n_hits, occupied)
    check_edge_cases(subset)
