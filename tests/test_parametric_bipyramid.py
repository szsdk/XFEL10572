import math

import numpy as np
import pytest
import trimesh

from spb_pipeline.geometry import (
    ParametricBipyramid,
    clear_topology_cache,
    topology_cache_info,
)


@pytest.mark.parametrize(
    "model",
    [
        ParametricBipyramid(),
        ParametricBipyramid(n_edges=3, corner_truncation=0.2),
        ParametricBipyramid(
            n_edges=5,
            bend_angle=math.radians(45),
            twist_angle=math.radians(60),
            corner_truncation=0.2,
        ),
        ParametricBipyramid(
            n_edges=12,
            bend_angle=math.radians(-90),
            twist_angle=math.radians(-180),
            corner_truncation=0.45,
            segments_per_half=12,
        ),
    ],
)
def test_representative_meshes_are_valid(model: ParametricBipyramid) -> None:
    mesh = model.to_mesh()
    assert isinstance(mesh, trimesh.Trimesh)
    assert mesh.is_watertight
    assert mesh.is_winding_consistent
    assert mesh.is_volume
    assert np.all(mesh.nondegenerate_faces())
    assert mesh.volume > 0
    assert mesh.area > 0


def test_unmodified_five_fold_mesh_matches_frustum_volume() -> None:
    model = ParametricBipyramid(
        n_edges=5,
        length=100,
        radius=15,
        end_radius=3,
        bend_angle=0,
        twist_angle=0,
        corner_truncation=0,
    )
    middle_area = 5 * model.radius**2 * math.sin(2 * math.pi / 5) / 2
    end_area = 5 * model.end_radius**2 * math.sin(2 * math.pi / 5) / 2
    expected = model.length / 3 * (
        middle_area + math.sqrt(middle_area * end_area) + end_area
    )
    assert model.to_mesh().volume == pytest.approx(expected, rel=1e-12)


def test_corner_truncation_doubles_ring_vertices() -> None:
    sharp = ParametricBipyramid(n_edges=7, corner_truncation=0)
    bevelled = ParametricBipyramid(n_edges=7, corner_truncation=0.25)
    assert sharp.ring_vertex_count == 7
    assert bevelled.ring_vertex_count == 14


def test_geomft_decomposition_matches_mesh_volume() -> None:
    model = ParametricBipyramid(
        bend_angle=math.radians(35),
        twist_angle=math.radians(80),
        corner_truncation=0.2,
    )
    objects = model.to_geomft()
    geomft_volume = float(np.linalg.det(objects["transform"]).sum() / 6)
    assert geomft_volume == pytest.approx(model.to_mesh().volume, rel=2e-6)


def test_topology_cache_reuses_discrete_connectivity() -> None:
    clear_topology_cache()
    ParametricBipyramid(corner_truncation=0.2).to_mesh(validate=False)
    first = topology_cache_info()
    assert (first.hits, first.misses, first.currsize) == (0, 1, 1)

    # Continuous coordinates and the amount of a nonzero bevel do not alter
    # topology, and the GeomFT path shares the exact same cache entry.
    ParametricBipyramid(
        length=120,
        bend_angle=0.2,
        twist_angle=0.4,
        corner_truncation=0.35,
    ).to_geomft()
    reused = topology_cache_info()
    assert (reused.hits, reused.misses, reused.currsize) == (1, 1, 1)

    # Sharp corners and another axial segmentation each require new topology.
    ParametricBipyramid(corner_truncation=0).to_mesh(validate=False)
    ParametricBipyramid(
        corner_truncation=0.2, segments_per_half=12
    ).to_mesh(validate=False)
    changed = topology_cache_info()
    assert (changed.hits, changed.misses, changed.currsize) == (1, 3, 3)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_edges": 2}, "n_edges"),
        ({"end_radius": 15}, "end_radius"),
        ({"corner_truncation": 0.5}, "corner_truncation"),
        ({"corner_truncation": -0.01}, "corner_truncation"),
        ({"bend_angle": math.pi}, "bend_angle"),
        ({"twist_angle": math.pi + 0.01}, "twist_angle"),
        ({"segments_per_half": 0}, "segments_per_half"),
    ],
)
def test_invalid_parameters_are_rejected(
    kwargs: dict[str, float], message: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        ParametricBipyramid(**kwargs)
