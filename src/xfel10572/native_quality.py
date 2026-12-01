"""Check 4 x 4 sums exactly and locate isolated multi-photon native contributors."""

import numpy as np
from numba import njit


def contributors():
    p = np.arange(16 * 512 * 128, dtype=np.int32)
    return p // 65536 * 4096 + (p // 128 % 512 // 4) * 32 + p % 128 // 4


@njit
def inspect_native(
    one_idx,
    multi_idx,
    ones,
    multi,
    counts,
    bin_one_idx,
    bin_multi_idx,
    bin_ones,
    bin_multi,
    bin_counts,
    mapping,
    good,
    lit,
    photons,
):
    scratch = np.zeros(1048576, np.int32)
    binned = np.zeros(65536, np.int64)
    events = np.zeros(len(multi), np.bool_)
    for f in range(len(one_idx) - 1):
        a = ones[one_idx[f] : one_idx[f + 1]]
        b = multi[multi_idx[f] : multi_idx[f + 1]]
        v = counts[multi_idx[f] : multi_idx[f + 1]]
        scratch[a] = 1
        scratch[b] = v
        for sites in (a, b):
            for p in sites:
                k = scratch[p]
                binned[mapping[p]] += k
                lit[p] += 1
                photons[p] += k
        for i in range(bin_one_idx[f], bin_one_idx[f + 1]):
            binned[bin_ones[i]] -= 1
            if binned[bin_ones[i]] != 0:
                raise ValueError("Native sum differs from bin4 single")
        for i in range(bin_multi_idx[f], bin_multi_idx[f + 1]):
            binned[bin_multi[i]] -= bin_counts[i]
            if binned[bin_multi[i]] != 0:
                raise ValueError("Native sum differs from bin4 multiple")
        for j, p in enumerate(b):
            if v[j] < 3 or not good[p]:
                continue
            # Bound the neighborhood to the same 64 x 64 ASIC.
            row, col = (p // 128) % 64, p % 64
            maximum, peers = 0, 0
            for di in range(-1, 2):
                for dj in range(-1, 2):
                    if (di or dj) and 0 <= row + di < 64 and 0 <= col + dj < 64:
                        q = int(p) + 128 * di + dj
                        if good[q]:
                            maximum = max(maximum, scratch[q])
                            peers += 1
            if peers >= 3 and v[j] >= 3 * (1 + maximum):
                events[int(multi_idx[f]) + j] = True
        for sites in (a, b):
            for p in sites:
                if binned[mapping[p]] != 0:
                    raise ValueError("Native signal absent from stored bin4")
                scratch[p] = 0
    return events
