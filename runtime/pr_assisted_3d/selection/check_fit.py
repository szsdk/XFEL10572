"""Generate independent continuous-solid diffraction and check GPU model recovery."""

import argparse
import json
from pathlib import Path

import cupy as cp
import numpy as np
from scipy.special import roots_legendre
from scipy.spatial.transform import Rotation

from xfel10572.pr3d.inputs import InputRelease
from xfel10572.pr3d.selection.fitting import MODEL_KEYS, axes
from xfel10572.pr3d.selection.mcmc import fit_counts
from xfel10572.pr3d.selection.model import Likelihood
from xfel10572.pr3d.selection.provenance import binding, publish
from xfel10572.pr3d.selection.fitting import SOURCES


def continuous_intensity(q, length, diameter, tip_ratio):
    """Integrate a solid by splitting each pentagon into five triangles.

    Gaussian quadrature integrates axial height and triangle radial fraction.
    The line segment between adjacent vertices is integrated analytically.
    """
    height, weight_z = roots_legendre(44)
    height = (height + 1) / 2
    weight_z /= 2
    u, weight_u = roots_legendre(28)
    u = (u + 1) / 2
    weight_u /= 2
    radius = diameter / 2 * (1 - (1 - tip_ratio) * height)
    z = cp.asarray(height * length / 2)
    disk_weights = cp.asarray(
        (weight_z * radius**2)[:, None] * (weight_u * u)[None, :]
    )
    transverse = cp.asarray(radius[:, None] * u[None, :])
    axis = 2*np.pi*np.arange(5)/5
    basis = np.column_stack((np.cos(axis), np.sin(axis)))
    q = cp.asarray(q)
    pieces = []
    for sl in range(0, len(q), 256):
        block = q[sl:sl+256]
        dot = block[:, :2] @ cp.asarray(basis.T)
        axial = cp.cos(2*np.pi*block[:, 2, None]*z[None, :])
        amp = cp.zeros(len(block), dtype=cp.complex128)
        for corner in range(5):
            a = dot[:, corner]
            b = dot[:, (corner + 1) % 5]
            midpoint = ((a + b) / 2)[:, None, None] * transverse
            difference = (b - a)[:, None, None] * transverse
            segment = cp.exp(2j*np.pi*midpoint) * cp.sinc(difference)
            amp += cp.sum(segment * axial[:, :, None] * disk_weights, axis=(1, 2))
        pieces.append(cp.abs(amp / (5*disk_weights.sum()))**2)
    return cp.concatenate(pieces).get()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    conf = json.loads(Path("runtime/pr_assisted_3d/selection/config.json").read_text())
    conf = {k: conf[k] for k in MODEL_KEYS}
    release = InputRelease()
    release_source = release.open("discovery", "A", radius=(40, 240))
    detector = release_source.detector
    dest = args.output.resolve() / "fit-check"
    spec = binding("fit-check", release, conf, "A", 0, [*SOURCES, Path(__file__)], [])
    with publish(dest, spec) as work:
        if work is None:
            return
        model = Likelihood(detector.coor, detector.factor, conf, detector.ewald_rad)
        q = detector.coor / model.scale
        params = np.array([[96, 29, -5.8], [104, 32, -5.5], [89, 27, -5.7],
                           [109, 34, -6.0], [99, 31, -5.5], [94, 30, -5.9]])
        rotations = Rotation.from_euler("ZYZ", [
            (14, 86, 21), (58, 71, 51), (117, 52, 33),
            (194, 34, 41), (253, 22, 16), (317, 12, 57),
        ], degrees=True)
        tips = np.array([1, 0, 2, 1, 0, 2], dtype=np.int32)
        photons = np.array([6500, 4500, 3500, 7000, 4800, 3000])
        predicted = model.predicted_rates(params, rotations.as_quat(), tips).get()
        simulated = np.stack([
            continuous_intensity(q @ r, p[0], p[1], conf["tip_ratios"][tip]) + 10**p[2]
            for p, r, tip in zip(params, rotations.as_matrix(), tips)
        ])
        predicted *= detector.factor
        simulated *= detector.factor
        p = simulated / simulated.sum(axis=1, keepdims=True)
        approx = predicted / predicted.sum(axis=1, keepdims=True)
        tv = 0.5*np.abs(p-approx).sum(axis=1)
        if tv.max() > 0.065:
            raise ValueError(f"Fourier grid disagrees with continuous integration: {tv}")
        rng = np.random.default_rng(6254)
        counts = np.stack([rng.multinomial(int(n), prob) for n, prob in zip(photons, p)])
        result = fit_counts(model, counts, 100731)
        q_true = rotations.as_quat()
        fitted = result["params"]
        axis_error = np.rad2deg(np.arccos(
            np.clip(np.abs(np.sum(axes(q_true)*axes(result["quats"]), axis=1)), 0, 1)
        ))
        dl = np.abs(params[:, 0]-fitted[:, 0])
        dd = np.abs(params[:, 1]-fitted[:, 1])
        consistent = (axis_error <= 12) & (dl <= 12) & (dd <= 5)

        # Verify the profile including exposure sums against an independent CPU calculation.
        gpu_scores, gpu_norm = model.scores(
            cp.asarray(counts, dtype=cp.float32), cp.asarray(photons, dtype=cp.float32),
            cp.arange(len(params), dtype=cp.int32), params, q_true, tips,
        )
        observed_cpu = np.sum(counts * np.log(predicted / detector.factor), axis=1)
        observed_cpu -= photons * np.log(predicted.sum(axis=1))
        discrepancy = np.abs(observed_cpu-gpu_scores)
        report = {
            "independent_detector_probability_total_variation": tv.tolist(),
            "angle_errors_deg": axis_error.tolist(),
            "length_errors_nm": dl.tolist(), "diameter_errors_nm": dd.tolist(),
            "truth_photons": photons.tolist(),
            "recovered_within_joint_tolerances": int(consistent.sum()),
            "gpu_cpu_max_loglikelihood_discrepancy": float(discrepancy.max()),
            "positive_finite_normalizers": bool(np.all(np.isfinite(gpu_norm) & (gpu_norm > 0))),
        }
        print(json.dumps(report, indent=2), flush=True)
        if discrepancy.max() > 0.02 or consistent.sum() < 3 or not report["positive_finite_normalizers"]:
            raise ValueError("Synthetic forward-model or fit recovery check failed")
        (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
