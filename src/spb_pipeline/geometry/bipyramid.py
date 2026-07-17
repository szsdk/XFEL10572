"""Parametric polygonal bipyramid-like particle geometry.

All length parameters use the caller's units; mixing units in one model is not
valid.  Angles are in radians.  ``ParametricBipyramid()`` defaults to a
100-by-30 unit, five-fold, flat-ended particle like the original
``FiveFoldBipyramid``.

The shape is a polygonal cross-section swept along a centreline:

* ``bend_angle`` is the total change in centreline tangent from the lower to
  the upper end.  Bending is a constant-curvature circular arc in the x-y
  plane, with the middle ring fixed at the origin and tangent to +y.
* ``twist_angle`` is the relative rotation of the upper cross-section with
  respect to the lower one.  The lower and upper rings rotate by half that
  amount in opposite directions about their local centreline tangents.
* ``corner_truncation`` cuts each original polygon corner at that fraction of
  both adjacent edge lengths.  Zero is sharp; values must remain below 0.5 so
  neighbouring cuts cannot meet or cross.

The radius varies linearly from ``end_radius`` at each flat cap to ``radius``
at the middle ring.  ``segments_per_half`` controls the piecewise-linear sweep
resolution on either side of the middle ring.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import geomft
from numba import njit
import numpy as np
import trimesh


@dataclass(frozen=True, slots=True)
class _BipyramidTopology:
    """Immutable connectivity shared by geometries with the same topology."""

    faces: np.ndarray
    tetrahedra: np.ndarray


@lru_cache(maxsize=128)
def _cached_topology(
    n_edges: int, corners_truncated: bool, segments_per_half: int
) -> _BipyramidTopology:
    """Build connectivity once for each discrete topology combination."""
    side_count = 2 * n_edges if corners_truncated else n_edges
    ring_count = 2 * segments_per_half + 1

    faces = np.empty(((ring_count - 1) * side_count * 2 + 2 * side_count, 3), dtype=np.int64)
    face_index = 0
    for ring_index in range(ring_count - 1):
        lower_offset = ring_index * side_count
        upper_offset = (ring_index + 1) * side_count
        for edge in range(side_count):
            following = (edge + 1) % side_count
            lower = lower_offset + edge
            lower_next = lower_offset + following
            upper = upper_offset + edge
            upper_next = upper_offset + following
            faces[face_index] = (lower, upper, upper_next)
            faces[face_index + 1] = (lower, upper_next, lower_next)
            face_index += 2

    bottom_centre = ring_count * side_count
    top_centre = bottom_centre + 1
    top_offset = (ring_count - 1) * side_count
    for edge in range(side_count):
        following = (edge + 1) % side_count
        faces[face_index] = (bottom_centre, edge, following)
        faces[face_index + 1] = (
            top_centre,
            top_offset + following,
            top_offset + edge,
        )
        face_index += 2

    tetrahedra = np.empty(
        ((ring_count - 1) * side_count * 3, 4), dtype=np.int64
    )
    tetrahedron_index = 0
    centre_offset = ring_count * side_count
    for ring_index in range(ring_count - 1):
        lower_offset = ring_index * side_count
        upper_offset = (ring_index + 1) * side_count
        lower_centre = centre_offset + ring_index
        upper_centre = lower_centre + 1
        for edge in range(side_count):
            following = (edge + 1) % side_count
            lower = lower_offset + edge
            lower_next = lower_offset + following
            upper = upper_offset + edge
            upper_next = upper_offset + following
            tetrahedra[tetrahedron_index] = (
                lower_centre,
                lower,
                lower_next,
                upper_next,
            )
            tetrahedra[tetrahedron_index + 1] = (
                lower_centre,
                lower,
                upper,
                upper_next,
            )
            tetrahedra[tetrahedron_index + 2] = (
                lower_centre,
                upper_centre,
                upper,
                upper_next,
            )
            tetrahedron_index += 3

    # Prevent a caller or Trimesh from corrupting connectivity reused later.
    faces.flags.writeable = False
    tetrahedra.flags.writeable = False
    return _BipyramidTopology(faces=faces, tetrahedra=tetrahedra)


def topology_cache_info():
    """Return hit/miss statistics for the in-process topology LRU cache."""
    return _cached_topology.cache_info()


def clear_topology_cache() -> None:
    """Clear cached topology, primarily for tests and performance diagnostics."""
    _cached_topology.cache_clear()


@njit(cache=True, nogil=True)
def _generate_rings_numba(
    n_edges: int,
    length: float,
    radius: float,
    end_radius: float,
    bend_angle: float,
    twist_angle: float,
    corner_truncation: float,
    segments_per_half: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate continuous coordinates; Numba caches machine code on disk."""
    corners_truncated = corner_truncation != 0.0
    side_count = 2 * n_edges if corners_truncated else n_edges
    ring_count = 2 * segments_per_half + 1

    parent_polygon = np.empty((n_edges, 2), dtype=np.float64)
    for edge in range(n_edges):
        angle = 2.0 * np.pi * edge / n_edges + np.pi / 2.0
        parent_polygon[edge, 0] = np.cos(angle)
        parent_polygon[edge, 1] = np.sin(angle)

    unit_polygon = np.empty((side_count, 2), dtype=np.float64)
    if corners_truncated:
        cut = corner_truncation
        for edge in range(n_edges):
            previous = (edge - 1) % n_edges
            following = (edge + 1) % n_edges
            unit_polygon[2 * edge] = (
                (1.0 - cut) * parent_polygon[edge] + cut * parent_polygon[previous]
            )
            unit_polygon[2 * edge + 1] = (
                (1.0 - cut) * parent_polygon[edge] + cut * parent_polygon[following]
            )
    else:
        unit_polygon[:, :] = parent_polygon

    rings = np.empty((ring_count, side_count, 3), dtype=np.float64)
    centres = np.empty((ring_count, 3), dtype=np.float64)
    curvature = bend_angle / length
    for ring_index in range(ring_count):
        normalized_position = -1.0 + 2.0 * ring_index / (ring_count - 1)
        arc_position = normalized_position * length / 2.0
        tangent_angle = curvature * arc_position
        if curvature == 0.0:
            centre_x = 0.0
            centre_y = arc_position
        else:
            centre_x = (1.0 - np.cos(tangent_angle)) / curvature
            centre_y = np.sin(tangent_angle) / curvature
        centres[ring_index, 0] = centre_x
        centres[ring_index, 1] = centre_y
        centres[ring_index, 2] = 0.0

        ring_radius = end_radius + (radius - end_radius) * (
            1.0 - abs(normalized_position)
        )
        section_twist = normalized_position * twist_angle / 2.0
        twist_cosine = np.cos(section_twist)
        twist_sine = np.sin(section_twist)
        normal_x = np.cos(tangent_angle)
        normal_y = -np.sin(tangent_angle)
        for vertex_index in range(side_count):
            polygon_u = unit_polygon[vertex_index, 0]
            polygon_v = unit_polygon[vertex_index, 1]
            rotated_u = twist_cosine * polygon_u - twist_sine * polygon_v
            rotated_v = twist_sine * polygon_u + twist_cosine * polygon_v
            rings[ring_index, vertex_index, 0] = (
                centre_x + ring_radius * rotated_u * normal_x
            )
            rings[ring_index, vertex_index, 1] = (
                centre_y + ring_radius * rotated_u * normal_y
            )
            rings[ring_index, vertex_index, 2] = ring_radius * rotated_v
    return rings, centres


@dataclass(frozen=True, slots=True)
class ParametricBipyramid:
    """A bent, twisted, corner-truncated polygonal bipyramid.

    Parameters
    ----------
    n_edges:
        Number of sides in the parent regular polygon.  Integer >= 3.  Default
        5.  With nonzero corner truncation, each ring has ``2 * n_edges``
        vertices because every original corner becomes a short bevel edge.
    length:
        Centreline arc length from one flat end to the other, in arbitrary
        caller-selected length units.  Must be finite and > 0.  Default 100.
    radius:
        Circumradius of the uncut middle polygon, in the same units as
        ``length``.  Must be finite and > 0.  Default 15.
    end_radius:
        Circumradius of both flat end polygons, in the same units.  Must obey
        ``0 < end_radius < radius``.  Default 3.
    bend_angle:
        Total tangent deflection along the centreline, in radians.  Positive
        values bend toward +x and negative values toward -x.  Must satisfy
        ``abs(bend_angle) < pi`` and the local non-folding condition
        ``abs(bend_angle) * radius < length``.  Default 0.
    twist_angle:
        Relative upper-versus-lower cross-section rotation about the local
        centreline tangent, in radians.  Must lie in ``[-pi, pi]``.  Default 0.
    corner_truncation:
        Fraction of each adjacent parent-polygon edge removed at every
        original corner.  Valid range is ``[0, 0.5)``.  Default 0 (sharp).
    segments_per_half:
        Number of axial sweep intervals from a flat end to the middle ring.
        Integer >= 1.  More segments better resolve bend and twist.  Default 8.
    """

    n_edges: int = 5
    length: float = 100.0
    radius: float = 15.0
    end_radius: float = 3.0
    bend_angle: float = 0.0
    twist_angle: float = 0.0
    corner_truncation: float = 0.0
    segments_per_half: int = 8

    def __post_init__(self) -> None:
        if isinstance(self.n_edges, bool) or not isinstance(self.n_edges, int):
            raise TypeError("n_edges must be an integer")
        if self.n_edges < 3:
            raise ValueError("n_edges must be at least 3")
        if isinstance(self.segments_per_half, bool) or not isinstance(
            self.segments_per_half, int
        ):
            raise TypeError("segments_per_half must be an integer")
        if self.segments_per_half < 1:
            raise ValueError("segments_per_half must be at least 1")

        dimensions = {
            "length": self.length,
            "radius": self.radius,
            "end_radius": self.end_radius,
        }
        for name, value in dimensions.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.end_radius >= self.radius:
            raise ValueError("end_radius must be smaller than radius")

        angles = {"bend_angle": self.bend_angle, "twist_angle": self.twist_angle}
        for name, value in angles.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if abs(self.bend_angle) >= math.pi:
            raise ValueError("abs(bend_angle) must be less than pi radians")
        if abs(self.bend_angle) * self.radius >= self.length:
            raise ValueError(
                "bend is too tight for the radius: require "
                "abs(bend_angle) * radius < length"
            )
        if abs(self.twist_angle) > math.pi:
            raise ValueError("twist_angle must lie between -pi and pi radians")

        if not math.isfinite(self.corner_truncation):
            raise ValueError("corner_truncation must be finite")
        if not 0 <= self.corner_truncation < 0.5:
            raise ValueError("corner_truncation must satisfy 0 <= value < 0.5")

    @property
    def ring_vertex_count(self) -> int:
        """Number of vertices in each swept polygon ring."""
        return self.n_edges if self.corner_truncation == 0 else 2 * self.n_edges

    @property
    def ring_count(self) -> int:
        """Number of polygon rings, including both ends and the middle."""
        return 2 * self.segments_per_half + 1

    def _rings_and_centres(self) -> tuple[np.ndarray, np.ndarray]:
        return _generate_rings_numba(
            self.n_edges,
            float(self.length),
            float(self.radius),
            float(self.end_radius),
            float(self.bend_angle),
            float(self.twist_angle),
            float(self.corner_truncation),
            self.segments_per_half,
        )

    def _topology(self) -> _BipyramidTopology:
        return _cached_topology(
            self.n_edges,
            self.corner_truncation != 0,
            self.segments_per_half,
        )

    def to_mesh(self, *, validate: bool = True) -> trimesh.Trimesh:
        """Build a closed, outward-oriented triangular mesh.

        Set ``validate=False`` in a trusted optimization loop to skip repeated
        O(faces) topology diagnostics. Connectivity and coordinate generation
        are identical in both modes.
        """
        rings, centres = self._rings_and_centres()
        vertices = np.vstack((rings.reshape(-1, 3), centres[[0, -1]]))
        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=self._topology().faces,
            process=False,
            validate=False,
        )
        if validate:
            nondegenerate = mesh.nondegenerate_faces()
            if not bool(np.all(nondegenerate)):
                raise RuntimeError(
                    "generated mesh unexpectedly contains degenerate faces"
                )
            if not mesh.is_watertight:
                raise RuntimeError("generated mesh is unexpectedly not watertight")
            if not mesh.is_winding_consistent:
                raise RuntimeError("generated mesh has inconsistent face winding")
            if mesh.volume <= 0:
                raise RuntimeError("generated mesh is not outward oriented")
        return mesh

    def to_geomft(self, density: float = 1.0) -> np.ndarray:
        """Return a tetrahedral GeomFT representation of the swept solid.

        Each interval between polygon rings is split into triangular prisms,
        then into three non-overlapping tetrahedra.  This is both a bridge to
        the project's GeomFT visualization convention and a reusable starting
        point for a later Fourier-space fitting model.
        """
        if not math.isfinite(density):
            raise ValueError("density must be finite")
        rings, centres = self._rings_and_centres()
        points = np.vstack((rings.reshape(-1, 3), centres))
        tetrahedra = points[self._topology().tetrahedra]
        shifts = tetrahedra[:, 0].copy()
        transforms = tetrahedra[:, 1:] - shifts[:, None, :]
        determinants = np.linalg.det(transforms)
        if np.any(np.abs(determinants) <= np.finfo(np.float64).eps):
            raise RuntimeError("generated GeomFT decomposition is degenerate")
        negative = determinants < 0
        transforms[negative] = transforms[negative][:, [0, 2, 1], :]

        return geomft.build_objs_array(
            type_ids=geomft.GeomType.TETRAHEDRON.value,
            transforms=transforms.astype(np.float32, copy=False)[None, ...],
            shifts=shifts.astype(np.float32, copy=False),
            weights=np.full(len(transforms), density, dtype=np.float32),
        )[0]
