"""Fixed-angle detector-data means for one previously fitted model."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_array


def aligned_means(photons, detector, model, include):
    """Align hits once to the original model and accumulate count/exposure images."""
    angles = np.arange(360)
    side = model.shape[0]
    center = side // 2
    x, y = detector.coor[:, :2].T

    # Model array axes (row, column), rotated real-pixel detector coordinates.
    def coords(deg):
        angle = np.deg2rad(deg)
        c, s = np.cos(angle), np.sin(angle)
        return center + c * x - s * y, center + s * x + c * y

    score = np.empty((len(photons), len(angles)))
    sparse = csr_array(photons)
    for k in angles:
        intensity = map_coordinates(model, coords(k), order=1, mode="constant")
        rate = np.maximum(1e-8, intensity * detector.factor)
        score[:, k] = sparse @ np.log(rate / rate.sum())
    best = score.argmax(axis=1)
    means = []
    for keep in (np.ones_like(include), include):
        counts, exposure = np.zeros(side * side), np.zeros(side * side)
        for k in np.unique(best):
            hits = best == k
            u, v = (q[keep] for q in coords(k))
            i, j = np.floor(u).astype(int), np.floor(v).astype(int)
            assert (
                i.min() >= 0
                and j.min() >= 0
                and i.max() + 1 < side
                and j.max() + 1 < side
            )
            du, dv = u - i, v - j
            values = photons[hits][:, keep].sum(axis=0)
            for di, wi in [(0, 1 - du), (1, du)]:
                for dj, wj in [(0, 1 - dv), (1, dv)]:
                    index = (i + di) * side + j + dj
                    weight = wi * wj
                    counts += np.bincount(
                        index, weights=weight * values, minlength=side * side
                    )
                    exposure += np.bincount(
                        index,
                        weights=weight * detector.factor[keep] * hits.sum(),
                        minlength=side * side,
                    )
        means.append(
            np.divide(
                counts, exposure, out=np.full_like(counts, np.nan), where=exposure > 0
            ).reshape(side, side)
        )
    return best, means
