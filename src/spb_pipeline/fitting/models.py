"""Parametric particle models used by the MCMC fitting stage.

Lengths use the dimensionless coordinate conjugate to ``mc_spi``'s normalized
reciprocal-space coordinate ``q / ewald_radius``.  They are *not* micrometres.
The bipyramid is represented exactly as a union of tetrahedra, which lets
GeomFT evaluate its Fourier transform without voxelisation.
"""

from __future__ import annotations

from typing import Literal

import geomft
import mc_spi
from mc_spi._serialization import _registry, public_type_name
import numpy as np
from pydantic import model_validator

from spb_pipeline.geometry import ParametricBipyramid


# Beam calibration and the current p010572 v3 detector radius. A physical
# length L is represented in mc_spi as L / (lambda * ewald_radius). Job
# generation passes the radius read from the detector instead of trusting this
# default.
X_RAY_WAVELENGTH_NM = 0.20664032
EWALD_RADIUS = 8500.0


def nm_to_model_length(
    length_nm: float,
    wavelength_nm: float = X_RAY_WAVELENGTH_NM,
    ewald_radius: float = EWALD_RADIUS,
) -> float:
    """Convert a physical length in nm to mc_spi's dimensionless coordinate."""
    if wavelength_nm <= 0 or ewald_radius <= 0:
        raise ValueError("wavelength_nm and ewald_radius must be positive")
    return length_nm / (wavelength_nm * ewald_radius)


def model_length_to_nm(
    length: float,
    wavelength_nm: float = X_RAY_WAVELENGTH_NM,
    ewald_radius: float = EWALD_RADIUS,
) -> float:
    """Convert an mc_spi model length to a physical length in nm."""
    if wavelength_nm <= 0 or ewald_radius <= 0:
        raise ValueError("wavelength_nm and ewald_radius must be positive")
    return length * wavelength_nm * ewald_radius


class FiveFoldBipyramid(mc_spi.ParamModel):
    """Convex pentagonal bipyramid truncated by two flat pentagonal tips."""

    name: Literal["FiveFoldBipyramid"] = "FiveFoldBipyramid"
    length: float
    diameter: float
    tip_diameter: float
    density: float = 1.0

    @model_validator(mode="after")
    def _validate_dimensions(self) -> "FiveFoldBipyramid":
        if self.length <= 0 or self.diameter <= 0:
            raise ValueError("length and diameter must be positive")
        if not 0 <= self.tip_diameter < self.diameter:
            raise ValueError("tip_diameter must be non-negative and less than diameter")
        return self

    def vertices_and_faces(self) -> tuple[np.ndarray, list[tuple[int, ...]]]:
        """Return a display mesh with the long axis along y."""
        angles = 2 * np.pi * np.arange(5) / 5 + np.pi / 2
        equator_r = self.diameter / 2
        tip_r = self.tip_diameter / 2

        def ring(y: float, radius: float) -> np.ndarray:
            return np.column_stack(
                (radius * np.cos(angles), np.full(5, y), radius * np.sin(angles))
            )

        vertices = np.vstack(
            (
                ring(0.0, equator_r),
                ring(self.length / 2, tip_r),
                ring(-self.length / 2, tip_r),
            )
        ).astype(np.float64)
        faces: list[tuple[int, ...]] = []
        for idx in range(5):
            nxt = (idx + 1) % 5
            faces.append((idx, nxt, 5 + nxt, 5 + idx))
            faces.append((idx, 10 + idx, 10 + nxt, nxt))
        faces.extend((tuple(range(5, 10)), tuple(reversed(range(10, 15)))))
        return vertices, faces

    def _boundary_triangles(self) -> list[np.ndarray]:
        vertices, _ = self.vertices_and_faces()
        triangles: list[np.ndarray] = []
        for idx in range(5):
            nxt = (idx + 1) % 5
            # Split each trapezoidal side face into two triangles.
            triangles.extend(
                (
                    vertices[[idx, nxt, 5 + nxt]],
                    vertices[[idx, 5 + nxt, 5 + idx]],
                    vertices[[idx, 10 + idx, 10 + nxt]],
                    vertices[[idx, 10 + nxt, nxt]],
                )
            )
        # Triangulate the two flat pentagonal caps around their centres.
        top_centre = np.array((0.0, self.length / 2, 0.0))
        bottom_centre = np.array((0.0, -self.length / 2, 0.0))
        for idx in range(5):
            nxt = (idx + 1) % 5
            triangles.append(
                np.vstack((top_centre, vertices[5 + idx], vertices[5 + nxt]))
            )
            triangles.append(
                np.vstack((bottom_centre, vertices[10 + idx], vertices[10 + nxt]))
            )
        return triangles

    def fourier_transform(self) -> np.ndarray:
        origin = np.zeros(3, dtype=np.float64)
        transforms: list[np.ndarray] = []
        shifts: list[np.ndarray] = []
        for triangle in self._boundary_triangles():
            edges = np.vstack(
                (triangle[0] - origin, triangle[1] - origin, triangle[2] - origin)
            )
            if np.linalg.det(edges) < 0:
                edges[[1, 2]] = edges[[2, 1]]
            transforms.append(edges)
            shifts.append(origin)
        transforms_array = np.asarray(transforms, dtype=np.float32)[None, ...]
        return geomft.build_objs_array(
            type_ids=geomft.GeomType.TETRAHEDRON.value,
            transforms=transforms_array,
            shifts=np.asarray(shifts, dtype=np.float32),
            weights=np.full(len(transforms), self.density, dtype=np.float32),
        )[0]

    def volume(self) -> float:
        """Volume in cubed mc_spi model coordinates."""
        transforms = self.fourier_transform()["transform"]
        return float(np.linalg.det(transforms).sum() / 6)


class GeneralizedBipyramid(mc_spi.ParamModel):
    """Fitting wrapper around the reusable swept bipyramid geometry.

    ``n_edges`` and ``segments_per_half`` are constant topology parameters in
    the MCMC configuration. All other geometric fields are continuous model
    parameters. Lengths use mc_spi's normalized model coordinate and angles
    are radians.
    """

    name: Literal["GeneralizedBipyramid"] = "GeneralizedBipyramid"
    n_edges: int = 5
    segments_per_half: int = 4
    length: float
    radius: float
    end_radius: float
    bend_angle: float = 0.0
    twist_angle: float = 0.0
    corner_truncation: float = 0.15
    density: float = 1.0

    @model_validator(mode="after")
    def _validate_geometry(self) -> "GeneralizedBipyramid":
        self.geometry()
        return self

    def geometry(self) -> ParametricBipyramid:
        """Return the fitting-independent geometry for current parameters."""
        return ParametricBipyramid(
            n_edges=int(self.n_edges),
            segments_per_half=int(self.segments_per_half),
            length=float(self.length),
            radius=float(self.radius),
            end_radius=float(self.end_radius),
            bend_angle=float(self.bend_angle),
            twist_angle=float(self.twist_angle),
            corner_truncation=float(self.corner_truncation),
        )

    def fourier_transform(self) -> np.ndarray:
        """Return the exact swept-prism tetrahedral GeomFT representation."""
        return self.geometry().to_geomft(density=float(self.density))

    def volume(self) -> float:
        """Volume in cubed mc_spi model coordinates."""
        transforms = self.fourier_transform()["transform"]
        return float(np.linalg.det(transforms).sum() / 6)


def bipyramid_perturber(
    *,
    wavelength_nm: float = X_RAY_WAVELENGTH_NM,
    ewald_radius: float = EWALD_RADIUS,
) -> mc_spi.Perturber:
    """Search bounds centred on the 100 nm × 30 nm prior information."""
    return mc_spi.Perturber(
        children={
            "length": mc_spi.FloatPerturber(
                v_min=nm_to_model_length(70, wavelength_nm, ewald_radius),
                v_max=nm_to_model_length(130, wavelength_nm, ewald_radius),
                sigma=nm_to_model_length(8, wavelength_nm, ewald_radius),
            ),
            "diameter": mc_spi.FloatPerturber(
                v_min=nm_to_model_length(20, wavelength_nm, ewald_radius),
                v_max=nm_to_model_length(45, wavelength_nm, ewald_radius),
                sigma=nm_to_model_length(4, wavelength_nm, ewald_radius),
            ),
            "tip_diameter": mc_spi.FloatPerturber(
                v_min=nm_to_model_length(1, wavelength_nm, ewald_radius),
                v_max=nm_to_model_length(12, wavelength_nm, ewald_radius),
                sigma=nm_to_model_length(2, wavelength_nm, ewald_radius),
            ),
        }
    )


def build_five_fold_bipyramid_model(
    *,
    wavelength_nm: float = X_RAY_WAVELENGTH_NM,
    ewald_radius: float = EWALD_RADIUS,
) -> mc_spi.ParamModel:
    """Build the oriented particle plus fitted uniform detector background."""
    particle = FiveFoldBipyramid(
        length=nm_to_model_length(100, wavelength_nm, ewald_radius),
        diameter=nm_to_model_length(30, wavelength_nm, ewald_radius),
        tip_diameter=nm_to_model_length(6, wavelength_nm, ewald_radius),
        density=1.0,
        perturber=bipyramid_perturber(
            wavelength_nm=wavelength_nm, ewald_radius=ewald_radius
        ),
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
        background=1e-10,
        perturber=mc_spi.Perturber(
            children={
                "background": mc_spi.FloatPerturber(v_min=0.0, v_max=1e-9, sigma=5e-11)
            }
        ),
    )


def generalized_bipyramid_perturber(
    *,
    wavelength_nm: float = X_RAY_WAVELENGTH_NM,
    ewald_radius: float = EWALD_RADIUS,
) -> mc_spi.Perturber:
    """Continuous search bounds for the generalized five-fold particle."""
    return mc_spi.Perturber(
        children={
            "length": mc_spi.FloatPerturber(
                v_min=nm_to_model_length(70, wavelength_nm, ewald_radius),
                v_max=nm_to_model_length(130, wavelength_nm, ewald_radius),
                sigma=nm_to_model_length(8, wavelength_nm, ewald_radius),
            ),
            "radius": mc_spi.FloatPerturber(
                v_min=nm_to_model_length(10, wavelength_nm, ewald_radius),
                v_max=nm_to_model_length(22.5, wavelength_nm, ewald_radius),
                sigma=nm_to_model_length(2, wavelength_nm, ewald_radius),
            ),
            "end_radius": mc_spi.FloatPerturber(
                v_min=nm_to_model_length(0.5, wavelength_nm, ewald_radius),
                v_max=nm_to_model_length(6, wavelength_nm, ewald_radius),
                sigma=nm_to_model_length(1, wavelength_nm, ewald_radius),
            ),
            "bend_angle": mc_spi.FloatPerturber(
                v_min=-np.pi / 3,
                v_max=np.pi / 3,
                sigma=np.deg2rad(5),
            ),
            "twist_angle": mc_spi.FloatPerturber(
                v_min=-np.pi / 2,
                v_max=np.pi / 2,
                sigma=np.deg2rad(7.5),
            ),
            # Keep this strictly positive so every MCMC sample retains the
            # same 2*n_edges bevel topology and can reuse cached connectivity.
            "corner_truncation": mc_spi.FloatPerturber(
                v_min=0.01,
                v_max=0.45,
                sigma=0.03,
            ),
        }
    )


def build_generalized_bipyramid_model(
    *,
    wavelength_nm: float = X_RAY_WAVELENGTH_NM,
    ewald_radius: float = EWALD_RADIUS,
    n_edges: int = 5,
    segments_per_half: int = 4,
) -> mc_spi.ParamModel:
    """Build the generalized particle, orientation, and uniform background."""
    particle = GeneralizedBipyramid(
        n_edges=n_edges,
        segments_per_half=segments_per_half,
        length=nm_to_model_length(100, wavelength_nm, ewald_radius),
        radius=nm_to_model_length(15, wavelength_nm, ewald_radius),
        end_radius=nm_to_model_length(3, wavelength_nm, ewald_radius),
        bend_angle=0.0,
        twist_angle=0.0,
        corner_truncation=0.15,
        density=1.0,
        perturber=generalized_bipyramid_perturber(
            wavelength_nm=wavelength_nm, ewald_radius=ewald_radius
        ),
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
        background=1e-10,
        perturber=mc_spi.Perturber(
            children={
                "background": mc_spi.FloatPerturber(v_min=0.0, v_max=1e-9, sigma=5e-11)
            }
        ),
    )


for _model in (FiveFoldBipyramid, GeneralizedBipyramid):
    _registry[public_type_name(_model)] = _model
    _registry[f"{_model.__module__}.{_model.__qualname__}"] = _model
