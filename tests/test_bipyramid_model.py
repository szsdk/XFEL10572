import numpy as np
import pytest

from spb_pipeline.fitting.models import (
    FiveFoldBipyramid,
    GeneralizedBipyramid,
    build_generalized_bipyramid_model,
    model_length_to_nm,
    nm_to_model_length,
)


def test_mc_spi_normalized_coordinate_conversion() -> None:
    assert nm_to_model_length(100) == pytest.approx(100 / (0.20664032 * 8500))
    assert model_length_to_nm(nm_to_model_length(100)) == pytest.approx(100)


def test_conversion_can_use_detector_radius() -> None:
    assert nm_to_model_length(100, ewald_radius=340) == pytest.approx(
        100 / (0.20664032 * 340)
    )


def _pentagon_area(diameter: float) -> float:
    radius = diameter / 2
    return 5 * radius**2 * np.sin(2 * np.pi / 5) / 2


def test_tetrahedral_volume_matches_two_frusta() -> None:
    model = FiveFoldBipyramid(
        length=0.100, diameter=0.030, tip_diameter=0.006, density=1.0
    )
    equator = _pentagon_area(model.diameter)
    tip = _pentagon_area(model.tip_diameter)
    expected = 2 * (model.length / 2) / 3 * (equator + np.sqrt(equator * tip) + tip)
    assert model.volume() == pytest.approx(expected, rel=1e-6)
    assert model.fourier_transform().shape == (30,)


def test_flat_tip_must_be_smaller_than_equator() -> None:
    with pytest.raises(ValueError, match="tip_diameter"):
        FiveFoldBipyramid(length=0.100, diameter=0.030, tip_diameter=0.030, density=1.0)


def test_generalized_fitting_model_has_fixed_four_segment_topology() -> None:
    model = build_generalized_bipyramid_model(
        ewald_radius=8500, n_edges=5, segments_per_half=4
    )
    particle = model.particle.obj
    assert isinstance(particle, GeneralizedBipyramid)
    assert particle.n_edges == 5
    assert particle.segments_per_half == 4
    assert len(particle.fourier_transform()) == 240

    resolved = particle.resolved_perturber()
    assert set(resolved.children) >= {"n_edges", "segments_per_half"}
    assert type(resolved.children["n_edges"]).__name__ == "ConstPerturber"
    assert type(resolved.children["segments_per_half"]).__name__ == "ConstPerturber"


def test_generalized_model_serialization_round_trip() -> None:
    model = build_generalized_bipyramid_model(segments_per_half=4)
    rebuilt = model.from_numpy(model.to_numpy())
    particle = rebuilt.particle.obj
    assert isinstance(particle, GeneralizedBipyramid)
    assert particle.geometry().segments_per_half == 4
    assert particle.fourier_transform().shape == (240,)
