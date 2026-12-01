"""Sparse bin4 measurements on native detector columns."""

import numpy as np
from numba import njit


@njit
def measure(
    one_offsets,
    multi_offsets,
    ones,
    multi,
    counts,
    good,
    annulus,
    neighbors,
    band,
    masks,
    scope,
):
    """Scan once, clearing only occupied sites. Measure axis-aligned occupancy in raw module order."""
    n = len(one_offsets) - 1
    stats = np.zeros((n, 15), np.int64)
    radial = np.zeros((n, band.max() + 1, 2), np.int64)
    image = np.zeros(65537, np.int32)
    events = np.zeros(len(multi), np.bool_)
    for f in range(n):
        bad = masks[scope[f]]
        sites1 = ones[one_offsets[f] : one_offsets[f + 1]]
        sites2 = multi[multi_offsets[f] : multi_offsets[f + 1]]
        values = counts[multi_offsets[f] : multi_offsets[f + 1]]
        image[sites1] = 1
        image[sites2] = values
        # Occupancy of the two axes within each native 32 x 32 region.
        lines = np.zeros((2, 2048), np.int16)
        asic_lines = np.zeros((2, 4096), np.int16)
        for sites in (sites1, sites2):
            for p in sites:
                if not good[p]:
                    continue
                v = image[p]
                stats[f, 0] += v
                stats[f, 1] += v * annulus[p]
                radial[f, band[p], 0] += v
                if bad[p]:
                    stats[f, 2] += v
                    stats[f, 3] += v * annulus[p]
                    radial[f, band[p], 1] += v
                else:
                    stats[f, 4] += 1
                    stats[f, 5] = max(stats[f, 5], v)
                    block = (p // 512 * 2 + (p % 32 // 16)) * 16
                    asic_lines[0, block + (p // 32 % 16)] += 1
                    asic_lines[1, block + (p % 16)] += 1
                    lines[0, p // 32] += 1
                    lines[1, p // 1024 * 32 + p % 32] += 1
        for axis in range(2):
            strips = 0
            occupied = 0
            for line in np.flatnonzero(asic_lines[axis] >= 14):
                pos = line % 16
                # Require two measured flanks to distinguish an electronic stripe.
                if (
                    0 < pos < 15
                    and max(asic_lines[axis, line - 1], asic_lines[axis, line + 1]) <= 2
                ):
                    strips += 1
                    occupied += asic_lines[axis, line]
            stats[f, 13] = max(stats[f, 13], strips)
            stats[f, 14] = max(stats[f, 14], occupied)
        stats[f, 6] = lines.max()
        stats[f, 7] = (lines >= 28).sum()
        for j, p in enumerate(sites2):
            if not good[p] or values[j] < 3:
                continue
            near = neighbors[p]
            if near[2] == 65536:
                continue
            vmax = 0
            for q in near:
                vmax = max(vmax, image[q])
            if values[j] < 3 * (1 + vmax):
                continue
            events[int(multi_offsets[f]) + j] = True
            if values[j] >= 8 and values[j] >= 4 * (1 + vmax):
                stats[f, 8] += 1
                if not bad[p]:
                    stats[f, 9] += 1
                    stats[f, 10] += values[j]
        stats[f, 11] = image[39630]
        stats[f, 12] = (lines == 32).sum()
        image[sites1] = 0
        image[sites2] = 0
    return stats, radial, events


COLUMNS = [
    "photons_all_good",
    "photons_40_400",
    "removed_all",
    "removed_40_400",
    "clean_lit",
    "clean_peak",
    "max_line_lit",
    "lines_ge28",
    "isolated_raw",
    "isolated_clean",
    "isolated_clean_photons",
    "site39630",
    "full_lines",
    "isolated_strips",
    "strip_occupancy",
]


def scan(raw, det, radius, neighbors, bad, scope=None):
    if scope is None:
        scope = np.zeros(raw.shape[0], dtype=np.int16)
        bad = bad[None, :]
    return measure(
        raw.ones_idx,
        raw.multi_idx,
        raw.place_ones,
        raw.place_multi,
        raw.count_multi,
        det.mask == 0,
        (radius >= 40) & (radius <= 400),
        neighbors,
        (radius // 40).astype(np.int32),
        bad,
        scope,
    )
