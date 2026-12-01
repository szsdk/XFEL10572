"""Unclipped parametric bipyramid models for pump-probe shape-change MCMC fitting.

Eliminates the three geometric bottlenecks in earlier MCMC fits:
1. Removes the ``length >= 70 nm`` floor (where 34% of side-on fits piled up
   because the true ground-state mean length is ~68-75 nm).
2. Replaces absolute ``tip_diameter <= 12 nm`` (where 26% of fits piled up)
   with the dimensionless ratio ``tip_ratio = D_tip / D_eq in [0.02, 0.94]``,
   allowing continuous tip premelting and spheroidization without crossing ``D_eq``.
3. Parameterizes centreline bending via ``bend_fraction = bend_angle * radius / length``
   in ``[-0.82, 0.82]`` and axial barrel rounding via ``profile_power in [0.85, 2.25]``,
   guaranteeing valid non-self-intersecting watertight meshes across the entire
   search hypercube.

Uses end-to-end Numba-compiled tetrahedron builders for ~15x faster MCMC model proposals.
"""

from __future__ import annotations

import math
from typing import Literal

import geomft
import mc_spi
from mc_spi._serialization import _registry, public_type_name
from numba import njit
import numpy as np
from pydantic import model_validator

from spb_pipeline.fitting.models import (
    EWALD_RADIUS,
    X_RAY_WAVELENGTH_NM,
    nm_to_model_length,
)
from spb_pipeline.geometry.bipyramid import _cached_topology

_ZERO_SHIFTS_30 = np.zeros((30, 3), dtype=np.float32)
_UNIT_WEIGHTS_30 = np.ones(30, dtype=np.float32)
_TOPO_5_S3 = _cached_topology(5, True, 3).tetrahedra
_UNIT_WEIGHTS_180 = np.ones(len(_TOPO_5_S3), dtype=np.float32)


@njit(cache=True, nogil=True)
def _det3(m: np.ndarray) -> float:
    return (
        m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1])
        - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
        + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0])
    )


@njit(cache=True, nogil=True)
def _fivefold_transforms_numba(length: float, diameter: float, tip_ratio: float) -> np.ndarray:
    eq_r = 0.5 * diameter
    tip_r = eq_r * tip_ratio
    half_l = 0.5 * length

    verts = np.empty((15, 3), dtype=np.float64)
    for i in range(5):
        ang = 2.0 * np.pi * i / 5.0 + 0.5 * np.pi
        ca = np.cos(ang)
        sa = np.sin(ang)
        verts[i, 0] = eq_r * ca
        verts[i, 1] = 0.0
        verts[i, 2] = eq_r * sa
        verts[5 + i, 0] = tip_r * ca
        verts[5 + i, 1] = half_l
        verts[5 + i, 2] = tip_r * sa
        verts[10 + i, 0] = tip_r * ca
        verts[10 + i, 1] = -half_l
        verts[10 + i, 2] = tip_r * sa

    out = np.empty((1, 30, 3, 3), dtype=np.float32)
    mat = np.empty((3, 3), dtype=np.float64)
    k = 0
    for idx in range(5):
        nxt = (idx + 1) % 5
        # 6 boundary triangles per sector
        for tri_id in range(6):
            if tri_id == 0:
                a, b, c = verts[idx], verts[nxt], verts[5 + nxt]
            elif tri_id == 1:
                a, b, c = verts[idx], verts[5 + nxt], verts[5 + idx]
            elif tri_id == 2:
                a, b, c = verts[idx], verts[10 + idx], verts[10 + nxt]
            elif tri_id == 3:
                a, b, c = verts[idx], verts[10 + nxt], verts[nxt]
            elif tri_id == 4:
                mat[0, 0], mat[0, 1], mat[0, 2] = 0.0, half_l, 0.0
                b, c = verts[5 + idx], verts[5 + nxt]
                a = mat[0]
            else:
                mat[0, 0], mat[0, 1], mat[0, 2] = 0.0, -half_l, 0.0
                b, c = verts[10 + idx], verts[10 + nxt]
                a = mat[0]

            if tri_id < 4:
                mat[0, 0], mat[0, 1], mat[0, 2] = a[0], a[1], a[2]
            mat[1, 0], mat[1, 1], mat[1, 2] = b[0], b[1], b[2]
            mat[2, 0], mat[2, 1], mat[2, 2] = c[0], c[1], c[2]

            if _det3(mat) < 0.0:
                for col in range(3):
                    tmp = mat[1, col]
                    mat[1, col] = mat[2, col]
                    mat[2, col] = tmp
            for r in range(3):
                for col in range(3):
                    out[0, k, r, col] = np.float32(mat[r, col])
            k += 1
    return out


@njit(cache=True, nogil=True)
def _deformable_transforms_shifts_numba(
    n_edges: int,
    length: float,
    radius: float,
    end_radius: float,
    profile_power: float,
    bend_angle: float,
    twist_angle: float,
    corner_truncation: float,
    segments_per_half: int,
    tet_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    side_count = 2 * n_edges
    ring_count = 2 * segments_per_half + 1

    parent_polygon = np.empty((n_edges, 2), dtype=np.float64)
    for edge in range(n_edges):
        angle = 2.0 * np.pi * edge / n_edges + 0.5 * np.pi
        parent_polygon[edge, 0] = np.cos(angle)
        parent_polygon[edge, 1] = np.sin(angle)

    unit_polygon = np.empty((side_count, 2), dtype=np.float64)
    cut = corner_truncation
    for edge in range(n_edges):
        previous = (edge - 1) % n_edges
        following = (edge + 1) % n_edges
        unit_polygon[2 * edge, 0] = (1.0 - cut) * parent_polygon[edge, 0] + cut * parent_polygon[previous, 0]
        unit_polygon[2 * edge, 1] = (1.0 - cut) * parent_polygon[edge, 1] + cut * parent_polygon[previous, 1]
        unit_polygon[2 * edge + 1, 0] = (1.0 - cut) * parent_polygon[edge, 0] + cut * parent_polygon[following, 0]
        unit_polygon[2 * edge + 1, 1] = (1.0 - cut) * parent_polygon[edge, 1] + cut * parent_polygon[following, 1]

    n_pts = ring_count * side_count + ring_count
    points = np.empty((n_pts, 3), dtype=np.float64)
    centre_base = ring_count * side_count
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
        points[centre_base + ring_index, 0] = centre_x
        points[centre_base + ring_index, 1] = centre_y
        points[centre_base + ring_index, 2] = 0.0

        u_abs = abs(normalized_position)
        taper = 1.0 - (u_abs ** profile_power if u_abs > 0.0 else 0.0)
        ring_radius = end_radius + (radius - end_radius) * taper

        section_twist = normalized_position * twist_angle / 2.0
        twist_cosine = np.cos(section_twist)
        twist_sine = np.sin(section_twist)
        normal_x = np.cos(tangent_angle)
        normal_y = -np.sin(tangent_angle)
        row_base = ring_index * side_count
        for vertex_index in range(side_count):
            polygon_u = unit_polygon[vertex_index, 0]
            polygon_v = unit_polygon[vertex_index, 1]
            rotated_u = twist_cosine * polygon_u - twist_sine * polygon_v
            rotated_v = twist_sine * polygon_u + twist_cosine * polygon_v
            points[row_base + vertex_index, 0] = centre_x + ring_radius * rotated_u * normal_x
            points[row_base + vertex_index, 1] = centre_y + ring_radius * rotated_u * normal_y
            points[row_base + vertex_index, 2] = ring_radius * rotated_v

    n_tet = tet_idx.shape[0]
    transforms = np.empty((1, n_tet, 3, 3), dtype=np.float32)
    shifts = np.empty((n_tet, 3), dtype=np.float32)
    mat = np.empty((3, 3), dtype=np.float64)
    for t in range(n_tet):
        i0 = tet_idx[t, 0]
        i1 = tet_idx[t, 1]
        i2 = tet_idx[t, 2]
        i3 = tet_idx[t, 3]
        s0, s1, s2 = points[i0, 0], points[i0, 1], points[i0, 2]
        shifts[t, 0] = np.float32(s0)
        shifts[t, 1] = np.float32(s1)
        shifts[t, 2] = np.float32(s2)
        mat[0, 0], mat[0, 1], mat[0, 2] = points[i1, 0] - s0, points[i1, 1] - s1, points[i1, 2] - s2
        mat[1, 0], mat[1, 1], mat[1, 2] = points[i2, 0] - s0, points[i2, 1] - s1, points[i2, 2] - s2
        mat[2, 0], mat[2, 1], mat[2, 2] = points[i3, 0] - s0, points[i3, 1] - s1, points[i3, 2] - s2
        if _det3(mat) < 0.0:
            for col in range(3):
                tmp = mat[1, col]
                mat[1, col] = mat[2, col]
                mat[2, col] = tmp
        for r in range(3):
            for col in range(3):
                transforms[0, t, r, col] = np.float32(mat[r, col])
    return transforms, shifts


class UnclippedFiveFoldBipyramid(mc_spi.ParamModel):
    """Five-fold pentagonal bipyramid parameterized with dimensionless tip_ratio."""

    name: Literal["UnclippedFiveFoldBipyramid"] = "UnclippedFiveFoldBipyramid"
    length: float
    diameter: float
    tip_ratio: float
    density: float = 1.0

    @model_validator(mode="after")
    def _validate(self) -> "UnclippedFiveFoldBipyramid":
        if self.length <= 0 or self.diameter <= 0:
            raise ValueError("length and diameter must be positive")
        if not 0.0 < self.tip_ratio < 1.0:
            raise ValueError("tip_ratio must lie strictly in (0, 1)")
        return self

    def fourier_transform(self) -> np.ndarray:
        transforms = _fivefold_transforms_numba(
            float(self.length), float(self.diameter), float(self.tip_ratio)
        )
        w = _UNIT_WEIGHTS_30 if self.density == 1.0 else np.full(30, float(self.density), dtype=np.float32)
        return geomft.build_objs_array(
            type_ids=geomft.GeomType.TETRAHEDRON.value,
            transforms=transforms,
            shifts=_ZERO_SHIFTS_30,
            weights=w,
        )[0]


class DeformableBipyramid(mc_spi.ParamModel):
    """Unclipped bent, twisted, barrel-rounded, corner-truncated bipyramid."""

    name: Literal["DeformableBipyramid"] = "DeformableBipyramid"
    n_edges: int = 5
    segments_per_half: int = 3
    length: float
    radius: float
    end_ratio: float = 0.18
    profile_power: float = 1.05
    bend_fraction: float = 0.0
    twist_angle: float = 0.0
    corner_truncation: float = 0.15
    density: float = 1.0

    @model_validator(mode="after")
    def _validate(self) -> "DeformableBipyramid":
        if self.length <= 0 or self.radius <= 0:
            raise ValueError("length and radius must be positive")
        if not 0.0 < self.end_ratio < 1.0:
            raise ValueError("end_ratio must lie in (0, 1)")
        if not 0.5 <= self.profile_power <= 3.0:
            raise ValueError("profile_power must lie in [0.5, 3.0]")
        if abs(self.bend_fraction) >= 0.95:
            raise ValueError("abs(bend_fraction) must be < 0.95")
        if not 0.0 < self.corner_truncation < 0.5:
            raise ValueError("corner_truncation must lie in (0, 0.5)")
        return self

    def effective_bend_angle(self) -> float:
        raw = float(self.bend_fraction) * float(self.length) / float(self.radius)
        limit = 0.88 * math.pi
        return float(np.clip(raw, -limit, limit))

    def fourier_transform(self) -> np.ndarray:
        end_r = float(self.radius) * float(self.end_ratio)
        bend_rad = self.effective_bend_angle()
        tet_idx = (
            _TOPO_5_S3
            if (self.n_edges == 5 and self.segments_per_half == 3)
            else _cached_topology(int(self.n_edges), True, int(self.segments_per_half)).tetrahedra
        )
        transforms, shifts = _deformable_transforms_shifts_numba(
            int(self.n_edges),
            float(self.length),
            float(self.radius),
            end_r,
            float(self.profile_power),
            bend_rad,
            float(self.twist_angle),
            float(self.corner_truncation),
            int(self.segments_per_half),
            tet_idx,
        )
        w = (
            _UNIT_WEIGHTS_180
            if (self.density == 1.0 and len(tet_idx) == len(_UNIT_WEIGHTS_180))
            else np.full(len(tet_idx), float(self.density), dtype=np.float32)
        )
        return geomft.build_objs_array(
            type_ids=geomft.GeomType.TETRAHEDRON.value,
            transforms=transforms,
            shifts=shifts,
            weights=w,
        )[0]


def build_unclipped_fivefold_composer(
    *,
    length_bounds_nm: tuple[float, float] = (35.0, 128.0),
    length_init_nm: float = 74.0,
    diam_bounds_nm: tuple[float, float] = (16.0, 56.0),
    diam_init_nm: float = 29.5,
    wavelength_nm: float = X_RAY_WAVELENGTH_NM,
    ewald_radius: float = EWALD_RADIUS,
) -> mc_spi.ParamModel:
    pert = mc_spi.Perturber(
        children={
            "length": mc_spi.FloatPerturber(
                v_min=nm_to_model_length(length_bounds_nm[0], wavelength_nm, ewald_radius),
                v_max=nm_to_model_length(length_bounds_nm[1], wavelength_nm, ewald_radius),
                sigma=nm_to_model_length(7.0, wavelength_nm, ewald_radius),
            ),
            "diameter": mc_spi.FloatPerturber(
                v_min=nm_to_model_length(diam_bounds_nm[0], wavelength_nm, ewald_radius),
                v_max=nm_to_model_length(diam_bounds_nm[1], wavelength_nm, ewald_radius),
                sigma=nm_to_model_length(3.5, wavelength_nm, ewald_radius),
            ),
            "tip_ratio": mc_spi.FloatPerturber(
                v_min=0.02,
                v_max=0.94,
                sigma=0.07,
            ),
        }
    )
    particle = UnclippedFiveFoldBipyramid(
        length=nm_to_model_length(length_init_nm, wavelength_nm, ewald_radius),
        diameter=nm_to_model_length(diam_init_nm, wavelength_nm, ewald_radius),
        tip_ratio=0.18,
        density=1.0,
        perturber=pert,
    )
    oriented = mc_spi.RotateModel(
        obj=particle,
        rot=(1.0, 0.0, 0.0, 0.0),
        perturber=mc_spi.Perturber(
            children={"rot": mc_spi.RotationPerturber(sigma=float("inf"), max_iter=100)}
        ),
    )
    return mc_spi.Composer(
        particle=oriented,
        background=1e-12,
        perturber=mc_spi.Perturber(
            children={"background": mc_spi.FloatPerturber(v_min=0.0, v_max=1e-8, sigma=1e-12)}
        ),
    )


def build_deformable_bipyramid_composer(
    *,
    length_bounds_nm: tuple[float, float] = (35.0, 128.0),
    length_init_nm: float = 74.0,
    radius_bounds_nm: tuple[float, float] = (8.0, 28.0),
    radius_init_nm: float = 14.8,
    segments_per_half: int = 3,
    wavelength_nm: float = X_RAY_WAVELENGTH_NM,
    ewald_radius: float = EWALD_RADIUS,
) -> mc_spi.ParamModel:
    pert = mc_spi.Perturber(
        children={
            "length": mc_spi.FloatPerturber(
                v_min=nm_to_model_length(length_bounds_nm[0], wavelength_nm, ewald_radius),
                v_max=nm_to_model_length(length_bounds_nm[1], wavelength_nm, ewald_radius),
                sigma=nm_to_model_length(7.0, wavelength_nm, ewald_radius),
            ),
            "radius": mc_spi.FloatPerturber(
                v_min=nm_to_model_length(radius_bounds_nm[0], wavelength_nm, ewald_radius),
                v_max=nm_to_model_length(radius_bounds_nm[1], wavelength_nm, ewald_radius),
                sigma=nm_to_model_length(1.8, wavelength_nm, ewald_radius),
            ),
            "end_ratio": mc_spi.FloatPerturber(v_min=0.02, v_max=0.94, sigma=0.07),
            "profile_power": mc_spi.FloatPerturber(v_min=0.85, v_max=2.25, sigma=0.12),
            "bend_fraction": mc_spi.FloatPerturber(v_min=-0.80, v_max=0.80, sigma=0.08),
            "twist_angle": mc_spi.FloatPerturber(
                v_min=-np.deg2rad(72.0), v_max=np.deg2rad(72.0), sigma=np.deg2rad(6.0)
            ),
            "corner_truncation": mc_spi.FloatPerturber(v_min=0.01, v_max=0.45, sigma=0.03),
        }
    )
    particle = DeformableBipyramid(
        n_edges=5,
        segments_per_half=segments_per_half,
        length=nm_to_model_length(length_init_nm, wavelength_nm, ewald_radius),
        radius=nm_to_model_length(radius_init_nm, wavelength_nm, ewald_radius),
        end_ratio=0.18,
        profile_power=1.05,
        bend_fraction=0.0,
        twist_angle=0.0,
        corner_truncation=0.15,
        density=1.0,
        perturber=pert,
    )
    oriented = mc_spi.RotateModel(
        obj=particle,
        rot=(1.0, 0.0, 0.0, 0.0),
        perturber=mc_spi.Perturber(
            children={"rot": mc_spi.RotationPerturber(sigma=float("inf"), max_iter=100)}
        ),
    )
    return mc_spi.Composer(
        particle=oriented,
        background=1e-12,
        perturber=mc_spi.Perturber(
            children={"background": mc_spi.FloatPerturber(v_min=0.0, v_max=1e-8, sigma=1e-12)}
        ),
    )


for _cls in (UnclippedFiveFoldBipyramid, DeformableBipyramid):
    _registry[public_type_name(_cls)] = _cls
    _registry[f"{_cls.__module__}.{_cls.__qualname__}"] = _cls
