"""Truncated D5h particle intensity and masked conditional count likelihood."""

from pathlib import Path

import cupy as cp
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc


def reference_intensity(tip_ratios, grid, samples, diameter, max_frequency):
    """Build unit-volume-normalized intensity for an axial-length-one solid."""
    pitch = samples / grid
    half_width = int(np.ceil(max_frequency / pitch)) + 2
    if half_width >= grid // 2:
        raise ValueError("FFT grid does not cover the allowed model frequencies")
    # Integrate the centered particle with eight subvoxels per real-space cell.
    xy_side = int(np.ceil(diameter * samples)) + 5
    xy_side += xy_side % 2
    z_side = samples + 6
    z_side += z_side % 2
    xy = cp.arange(xy_side, dtype=cp.float32) - xy_side // 2
    z = cp.arange(z_side, dtype=cp.float32) - z_side // 2
    sector = 2 * np.pi / 5
    middle_radius = diameter / 2
    output = []
    center = grid // 2
    for tip in tip_ratios:
        body = cp.zeros((xy_side, xy_side, z_side), dtype=cp.float32)
        for dx in (-0.25, 0.25):
            for dy in (-0.25, 0.25):
                x = (xy[:, None] + dx) / samples
                y = (xy[None, :] + dy) / samples
                angle = (cp.arctan2(y, x) % sector) - sector / 2
                gauge = cp.hypot(x, y) * cp.cos(angle)
                for dz in (-0.25, 0.25):
                    height = 2 * cp.abs(z + dz) / samples
                    apothem = middle_radius * (1 - (1 - tip) * height) * np.cos(np.pi / 5)
                    body += (gauge[:, :, None] <= apothem) & (height <= 1)
        padded = cp.zeros((grid, grid, grid), dtype=cp.float32)
        sl = slice(center-xy_side//2, center+xy_side//2)
        padded[sl, sl, center-z_side//2:center+z_side//2] = body
        ft = cp.fft.rfftn(padded)
        indices = cp.arange(-half_width, half_width+1)
        cropped = ft[(indices % grid)[:, None, None],
                     (indices % grid)[None, :, None], cp.abs(indices)[None, None, :]]
        # Negative z in a real-input FFT corresponds to conjugating all axes.
        cropped[:, :, :half_width] = cropped[::-1, ::-1, :half_width].copy()
        normalized = cp.abs(cropped / ft[0, 0, 0])**2
        output.append(normalized)
        del padded, ft, cropped
    cp.fft.config.get_plan_cache().clear()
    return cp.ascontiguousarray(cp.stack(output)), np.float32(pitch)


def states(params, quats, reference_diameter):
    """Map reciprocal lab vectors to affine-scaled particle coordinates."""
    matrix = Rotation.from_quat(quats).as_matrix()
    transverse = params[:, 1] / reference_diameter
    matrix *= np.column_stack((transverse, transverse, params[:, 0]))[:, None, :]
    return np.ascontiguousarray(
        np.column_stack((matrix.reshape(-1, 9), 10**params[:, 2])), dtype=np.float32
    )


class Likelihood:
    """Instrument and shape model with explicit conditioning on annulus photons."""

    def __init__(self, q, exposure, config, ewald, table=None):
        self.config = config
        self.length = config["length_nm"]
        self.diameter = config["diameter_nm"]
        self.background = config["log10_background"]
        self.tip_ratios = np.asarray(config["tip_ratios"])
        self.reference_diameter = config["reference_diameter_fraction"]
        self.scale = config["wavelength_nm"] * ewald
        q_scaled = q / self.scale
        max_frequency = np.linalg.norm(q_scaled, axis=1).max() * max(
            self.length[1], self.diameter[1] / self.reference_diameter
        )
        self.table, self.pitch = table if table is not None else reference_intensity(
            self.tip_ratios, config["fft_grid"], config["fft_real_samples_per_length"],
            self.reference_diameter, max_frequency,
        )
        self.side = np.int32(self.table.shape[-1])
        self.q = cp.asarray(q_scaled, dtype=cp.float32, order="C")
        self.exposure = cp.asarray(exposure, dtype=cp.float32)
        self.pixels = np.int32(len(q))
        if not np.all(np.isfinite(exposure) & (exposure > 0)):
            raise ValueError("Every modeled pixel needs positive finite exposure")
        kernel = Path(__file__).with_name("forward.cu").read_text()
        self.kernels = cp.RawModule(code=kernel)

    def geometry(self, params, quats, tips):
        packed = cp.asarray(states(params, quats, self.reference_diameter))
        return (self.table, self.side, self.pitch, packed, cp.asarray(tips, dtype=cp.int32),
                self.q)

    def predicted_rates(self, params, quats, tips):
        rates = cp.empty((len(params), int(self.pixels)), dtype=cp.float32)
        self.kernels.get_function("template_rates")(
            (len(params),), (128,), (*self.geometry(params, quats, tips), self.pixels, rates)
        )
        return rates

    def scores(self, data, photons, frame_index, params, quats, tips):
        scores = cp.empty(len(frame_index), dtype=cp.float64)
        total = cp.empty_like(scores)
        self.kernels.get_function("score")(
            (len(frame_index),), (128,),
            (*self.geometry(params, quats, tips), self.exposure, self.pixels, data, photons,
             frame_index, scores, total),
        )
        return scores.get(), total.get()

    def global_search(self, data, photons, seed):
        """Rank a seeded Sobol bank over size, background, tip and SO(3)."""
        num = self.config["search_templates"]
        if num <= 0 or num & (num - 1):
            raise ValueError("search_templates must be a positive power of two")
        points = qmc.Sobol(7, scramble=True, rng=seed).random_base2(num.bit_length()-1)
        params = qmc.scale(points[:, :3],
                           [self.length[0], self.diameter[0], self.background[0]],
                           [self.length[1], self.diameter[1], self.background[1]])
        # The exact D5h model identifies the axis sign through a proper rotation.
        # Search one hemisphere and one fifth of the axial roll.
        quats = Rotation.from_euler(
            "ZYZ", np.column_stack((2*np.pi*points[:, 3], np.arccos(points[:, 4]),
                                    2*np.pi/5*points[:, 5])),
        ).as_quat()
        tips = np.floor(points[:, 6] * len(self.tip_ratios)).astype(np.int32)
        order = np.empty((len(data), num), dtype=np.float32)
        for i in range(0, num, 256):
            sl = slice(i, min(i+256, num))
            rates = self.predicted_rates(params[sl], quats[sl], tips[sl])
            norm = rates @ self.exposure
            likelihood = data @ cp.log(rates).T - photons[:, None] * cp.log(norm)[None, :]
            order[:, sl] = likelihood.get()
        if not np.isfinite(order).all():
            raise ValueError("Nonfinite global proposal likelihood")
        top = np.argsort(order, axis=1)[:, -64:][:, ::-1]
        axes = Rotation.from_quat(quats).as_matrix()[:, :, 2]
        n_chains = self.config["chains"]
        chosen = np.empty((len(data), n_chains), dtype=np.int64)
        chosen[:, 0] = top[:, 0]
        for j in range(1, n_chains):
            previous = chosen[:, :j]
            same_axis = np.abs(np.einsum("fki,fji->fkj", axes[top], axes[previous])) > 0.97
            same_shape = (
                np.abs(params[top, None, 0] - params[previous, 0][:, None, :]) < 12
            ) & (
                np.abs(params[top, None, 1] - params[previous, 1][:, None, :]) < 7
            )
            unique = ~np.any(same_axis & same_shape, axis=2)
            chosen[:, j] = np.where(unique.any(axis=1),
                                     top[np.arange(len(data)), unique.argmax(axis=1)],
                                     top[:, j])
        return (params[chosen].reshape(-1, 3), quats[chosen].reshape(-1, 4),
                tips[chosen].ravel(), order[np.arange(len(data)), top[:, 0]])
