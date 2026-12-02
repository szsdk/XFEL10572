"""Poisson EMC on curved detector slices of a centered Cartesian intensity grid."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import sparse
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.spatial.transform import Rotation
from scipy.stats import qmc


@dataclass(frozen=True)
class Config:
    size: int
    voxel_size: float  # in native detector q-coordinate units
    seed: int
    beta: tuple[float, ...]
    rotations: tuple[int, ...]
    sampling: str = "sobol"
    friedel: bool = True
    fit_fluence_from: int = 1  # zero-based iteration, or schedule length to disable
    rotation_batch: int = 8
    floor: float = 1e-12

    def __post_init__(self):
        if self.size < 3 or self.size % 2 == 0:
            raise ValueError("Grid side must be odd and >=3")
        if not (np.isfinite(self.voxel_size) and self.voxel_size > 0
                and np.isfinite(self.floor) and self.floor > 0):
            raise ValueError("Invalid voxel spacing or rate floor")
        if (len(self.beta) != len(self.rotations) or not self.beta
                or not all(0 < b <= 1 for b in self.beta)
                or not all(isinstance(n, int) and n > 0 for n in self.rotations)
                or self.rotation_batch < 1 or self.fit_fluence_from < 0 or self.seed < 0):
            raise ValueError("Invalid seed, batch size or schedule")
        if self.sampling not in {"sobol", "octahedral"}:
            raise ValueError("Unknown sampling")
        if self.sampling == "octahedral" and set(self.rotations) != {24}:
            raise ValueError("Octahedral quadrature requires 24 orientations")


@dataclass(frozen=True)
class Measurements:
    """Ordered frame x pixel counts, native q xyz, summed bin exposure and fixed background.

    Background is intensity per unit exposure and unit fluence, in detector order.
    """
    counts: sparse.csr_matrix
    frame_id: np.ndarray
    pixel_id: np.ndarray
    q: np.ndarray
    exposure: np.ndarray
    background: np.ndarray

    def __post_init__(self):
        if not sparse.isspmatrix_csr(self.counts) or not self.counts.has_canonical_format:
            raise ValueError("Expected canonical CSR counts")
        n, p = self.counts.shape
        for ids, length in [(self.frame_id, n), (self.pixel_id, p)]:
            if (not length or ids.shape != (length,) or ids.dtype.kind not in "iu"
                    or len(np.unique(ids)) != length):
                raise ValueError("Empty, duplicate or invalid frame/pixel identity")
        if self.q.shape != (p, 3) or not np.isfinite(self.q).all():
            raise ValueError("Invalid q coordinates")
        if (self.exposure.shape != (p,) or not np.isfinite(self.exposure).all()
                or np.any(self.exposure <= 0)):
            raise ValueError("Invalid detector exposure")
        if (self.background.shape != (p,) or not np.isfinite(self.background).all()
                or np.any(self.background < 0)):
            raise ValueError("Invalid background")
        k = self.counts.data
        if not np.all(np.isfinite(k) & (k >= 0) & (k == np.floor(k))):
            raise ValueError("Counts must be finite nonnegative photon integers")
        if np.any(np.asarray(self.counts.sum(axis=1, dtype=float)) <= 0):
            raise ValueError("Fluence unidentified for an empty frame on active support")


@dataclass
class State:
    iteration: int
    intensity: np.ndarray
    coverage: np.ndarray
    fluence: np.ndarray
    direct_coverage: np.ndarray


def quadrature(config, n):
    """Equal weights. Uniform SO(3) push-forward of nested scrambled Sobol points."""
    if config.sampling == "octahedral":
        return Rotation.create_group("O")
    samples = qmc.Sobol(3, scramble=True, seed=config.seed).random_base2((n - 1).bit_length())
    u, a, b = samples[:n].T
    a, b = 2 * np.pi * a, 2 * np.pi * b
    quats = np.column_stack((np.sqrt(1-u)*np.sin(a), np.sqrt(1-u)*np.cos(a),
                             np.sqrt(u)*np.sin(b), np.sqrt(u)*np.cos(b)))
    return Rotation.from_quat(quats)


def stencils(q, matrices, config):
    """Trilinear expansion and its exact transpose use the same eight weights."""
    coord = np.einsum("rij,pj->rpi", matrices, q) / config.voxel_size + config.size // 2
    low = np.floor(coord).astype(np.int32)
    if low.min() < 0 or low.max() + 1 >= config.size:
        raise ValueError("Detector falls outside interpolation grid")
    frac = coord - low
    for corner in product(range(2), repeat=3):
        xyz = low + corner
        idx = (xyz[..., 0] * config.size + xyz[..., 1]) * config.size + xyz[..., 2]
        weight = np.prod(np.where(corner, frac, 1-frac), axis=2)
        yield idx, weight


class Engine:
    def __init__(self, data: Measurements, config: Config):
        self.data = data
        self.config = config
        self.totals = np.asarray(data.counts.sum(axis=1, dtype=float)).ravel()
        if np.max(np.linalg.norm(data.q, axis=1)) >= config.voxel_size * (config.size // 2):
            raise ValueError("Grid must contain every rotated detector coordinate")

    def initial(self):
        c, d = self.config, self.data
        mean = (self.totals.mean() - d.exposure @ d.background) / d.exposure.sum()
        if mean <= c.floor:
            raise ValueError("Background exhausts measured signal")
        rng = np.random.default_rng(c.seed)
        intensity = mean * rng.lognormal(0, 0.35, (c.size,)*3)
        if c.friedel:
            intensity = (intensity + intensity[::-1, ::-1, ::-1]) / 2
        return State(0, intensity, np.zeros_like(intensity), np.ones(len(self.totals)),
                     np.zeros_like(intensity))

    def check(self, state):
        c = self.config
        if (not 0 <= state.iteration <= len(c.beta) or
                state.intensity.shape != (c.size,)*3 or state.coverage.shape != state.intensity.shape
                or state.direct_coverage.shape != state.intensity.shape
                or state.fluence.shape != self.totals.shape or np.any(state.fluence <= 0)
                or not np.isclose(state.fluence.mean(), 1, atol=1e-12, rtol=0)):
            raise ValueError("Invalid iteration, shape or fluence normalization")
        for array in (state.intensity, state.coverage, state.fluence, state.direct_coverage):
            if not np.isfinite(array).all() or array.min() < 0:
                raise ValueError("Negative or nonfinite reconstruction state")

    def _slices(self, intensity, matrices):
        for start in range(0, len(matrices), self.config.rotation_batch):
            block = slice(start, min(start + self.config.rotation_batch, len(matrices)))
            stencil = list(stencils(self.data.q, matrices[block], self.config))
            signal = sum(weight * intensity.ravel()[idx] for idx, weight in stencil)
            rate = self.data.exposure * (signal + self.data.background)
            yield block, stencil, rate

    def step(self, state):
        self.check(state)
        c, d, i = self.config, self.data, state.iteration
        if i >= len(c.beta):
            raise ValueError("Schedule exhausted")
        mats = quadrature(c, c.rotations[i]).as_matrix()
        ll = np.empty((len(self.totals), len(mats)))
        totals = np.empty(len(mats))
        for block, _, rate in self._slices(state.intensity, mats):
            # Zero predicted rates are floored only for logarithms/division.
            totals[block] = rate.sum(axis=1)
            ll[:, block] = d.counts @ np.log(np.maximum(rate, c.floor)).T
            ll[:, block] -= state.fluence[:, None] * totals[block]

        log_evidence = logsumexp(ll, axis=1) - np.log(len(mats)) + self.totals*np.log(state.fluence)
        ll *= c.beta[i]
        ll -= logsumexp(ll, axis=1, keepdims=True)
        posterior = np.exp(ll)
        fluence = state.fluence
        if i >= c.fit_fluence_from:
            # Maximize expected Poisson log likelihood under mean(f)=1.
            expected = posterior @ totals
            delta = expected - expected.min()
            root = brentq(lambda x: np.mean(self.totals/(delta+x)) - 1,
                          self.totals.min()/len(fluence)/2, self.totals.max()*2,
                          xtol=np.finfo(float).tiny)
            fluence = self.totals/(delta+root)

        numerator = np.zeros(state.intensity.size)
        exposure = np.zeros_like(numerator)
        for block, stencil, rate in self._slices(state.intensity, mats):
            prob = posterior[:, block]
            weighted_counts = (d.counts.T @ prob).T
            ratio = weighted_counts * d.exposure / np.maximum(rate, c.floor)
            weight = (fluence @ prob)[:, None] * d.exposure
            for idx, kernel in stencil:
                numerator += np.bincount(idx.ravel(), (kernel*ratio).ravel(), minlength=len(numerator))
                exposure += np.bincount(idx.ravel(), (kernel*weight).ravel(), minlength=len(exposure))

        direct_coverage = exposure.reshape(state.intensity.shape)
        numerator *= state.intensity.ravel()
        if c.friedel:
            numerator = (numerator + numerator[::-1]) / 2
            exposure = (exposure + exposure[::-1]) / 2
        shape = state.intensity.shape
        updated = state.intensity.copy()
        np.divide(numerator, exposure, out=updated.ravel(), where=exposure > 0)
        new = State(i+1, updated, exposure.reshape(shape), fluence, direct_coverage)
        self.check(new)
        return new, dict(iteration=i+1, beta=c.beta[i], rotations=len(mats),
                         mean_log_likelihood=float(log_evidence.mean()),
                         mean_max_posterior=float(posterior.max(axis=1).mean()),
                         covered_voxels=int(np.count_nonzero(exposure)),
                         fluence_range=[float(fluence.min()), float(fluence.max())])
