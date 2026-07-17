# %% [markdown]
# # Detector mask review for p010572
#
# This notebook investigates the failed 16-class NeoEMC reconstruction before
# constructing a replacement detector mask. It deliberately treats run choice
# and detector masking as independent hypotheses.
#
# The reference p010482 mask notebook is used for its broad strategy—robust
# per-module statistics, a virtual beam stop, and explicit diagnostics—but its
# numerical thresholds are not copied.

# %%
from pathlib import Path
import csv
import json

import emcfile
import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binned_statistic

PROPOSAL = Path("/gpfs/exfel/u/scratch/SPB/202601/p010572")
PROJECT = PROPOSAL / "szsdk/XFEL10572"
RUN_INFO = PROJECT / "run_info.csv"
DETECTOR = PROPOSAL / "szsdk/det_260626.h5"
OUTPUT_DIR = PROPOSAL / "reconstruction/geometry"
OUTPUT_DETECTOR = OUTPUT_DIR / "detector_mask_v02.h5"
OUTPUT_BIN4 = OUTPUT_DIR / "detector_mask_v02_bin4.h5"
DATA_PATH = "entry_1/instrument_1/detector_1/data"
HIT_PATH = "entry_1/instrument_1/hit_indices"
RUNS = (19, 47)
SAMPLE_FRAMES = 256

# Selected from the analysis below, not copied from p010482.
BEAMSTOP_Q_MAX = 100.0
ROBUST_Z_THRESHOLD = 12.0

# %% [markdown]
# ## 1. Run provenance
#
# The original reconstruction combined runs 16, 19, and 47. The table below
# reads the irregular CSV with Python's CSV parser and retains the fields that
# matter for interpretation.

# %%
with RUN_INFO.open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.reader(stream))

run_rows = {}
for row in rows:
    try:
        run = int(row[0])
    except (ValueError, IndexError):
        continue
    if run in (16, 19, 47):
        run_rows[run] = {
            "run_type": row[1],
            "sample": row[2],
            "comments": row[17] if len(row) > 17 else "",
        }
run_rows

# %% [markdown]
# **Interpretation:** run 16 is silver-behenate geometry data explicitly marked
# `Ignore`; run 19 is silver-behenate powder at the far detector position; only
# run 47 contains the Au-bipyramid sample, and it is marked as a short run.
# Therefore the original input set was not a homogeneous sample dataset.
#
# Run 19 remains useful below only as an independent bright calibration dataset
# for finding detector-fixed anomalies. It must not be mixed into the sample
# reconstruction.

# %% [markdown]
# ## 2. Existing detector and sampled statistics
#
# Statistics are calculated from 256 uniformly spaced *selected hit frames* in
# each run. Run 19 provides bright powder illumination; run 47 provides an
# independent sample exposure. A pixel is called persistently abnormal only if
# it crosses the same robust threshold in both datasets.

# %%
detector = emcfile.detector(DETECTOR)
renderer = emcfile.det_render(detector)
frame_shape = (16, 512, 128)
q_radius = np.linalg.norm(detector.coor, axis=1).reshape(frame_shape)
existing_mask = detector.mask.reshape(frame_shape)

print(detector)
print("Existing mask values:", dict(zip(*np.unique(existing_mask, return_counts=True))))

# %%
def robust_z_by_module(values: np.ndarray) -> np.ndarray:
    result = np.zeros_like(values, dtype=np.float64)
    for module in range(values.shape[0]):
        panel = values[module]
        median = np.median(panel)
        mad = np.median(np.abs(panel - median))
        scale = 1.4826 * mad if mad > 0 else np.std(panel)
        if scale > 0:
            result[module] = (panel - median) / scale
    return result


def detector_statistics(run: int, sample_frames: int = SAMPLE_FRAMES) -> dict:
    path = PROPOSAL / f"vds/proc/r{run:04d}_proc.cxi"
    with h5py.File(path, "r") as handle:
        data = handle[DATA_PATH]
        hit_indices = handle[HIT_PATH][...]
        positions = np.linspace(0, len(hit_indices) - 1, min(sample_frames, len(hit_indices)), dtype=int)
        indices = hit_indices[positions]
        total = np.zeros(frame_shape, dtype=np.float64)
        total_sq = np.zeros(frame_shape, dtype=np.float64)
        nonpositive = np.zeros(frame_shape, dtype=np.uint16)
        for index in indices:
            frame = np.asarray(data[int(index)], dtype=np.float32)
            total += frame
            total_sq += frame * frame
            nonpositive += frame <= 0
    count = len(indices)
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean * mean, 0))
    return {
        "indices": indices,
        "mean": mean,
        "std": std,
        "nonpositive_fraction": nonpositive / count,
        "mean_z": robust_z_by_module(mean),
        "std_z": robust_z_by_module(std),
    }


stats = {run: detector_statistics(run) for run in RUNS}
{run: {"sampled_frames": len(value["indices"])} for run, value in stats.items()}

# %% [markdown]
# The data are already photonized and extremely sparse. Consequently,
# `nonpositive_fraction >= 0.995` labels most valid pixels as dead (about 97%
# for run 47), so the reference dead-pixel rule is invalid here. The supplied
# detector mask is retained as the source of structural/dead-pixel information.

# %%
for run, value in stats.items():
    fraction = value["nonpositive_fraction"]
    print(
        f"run {run}: nonpositive >= 0.995:",
        int(np.sum(fraction >= 0.995)), "/", fraction.size,
    )

# %% [markdown]
# ## 3. Beam-stop radius selection
#
# The radial profiles below use run 47, because this is the actual sample run.
# At q≈75 the median sampled intensity reaches zero, and by q≈100 even the 90th
# percentile is only one photon in 256 sampled frames. We therefore choose a
# conservative virtual beam-stop radius of **q = 100 pixels**. This removes the
# direct-beam-dominated core without copying the reference value of 180, which
# would discard substantially more low-q sample signal in this geometry.

# %%
edges = np.arange(20, 321, 10)
centers = (edges[:-1] + edges[1:]) / 2
sample_mean = stats[47]["mean"].ravel()
radial_median = binned_statistic(detector.coor[:, 0] * 0 + np.linalg.norm(detector.coor, axis=1), sample_mean, "median", edges).statistic
radial_p90 = binned_statistic(
    np.linalg.norm(detector.coor, axis=1), sample_mean,
    lambda values: np.percentile(values, 90), edges,
).statistic

fig, axis = plt.subplots(figsize=(8, 4))
axis.semilogy(centers, np.maximum(radial_median, 1e-5), "o-", label="median")
axis.semilogy(centers, np.maximum(radial_p90, 1e-5), "o-", label="90th percentile")
axis.axvline(BEAMSTOP_Q_MAX, color="tab:red", label=f"selected q={BEAMSTOP_Q_MAX:g}")
axis.set(xlabel="q radius (detector pixels)", ylabel="mean photons per frame", title="Run 47 radial intensity profile")
axis.legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Persistent hot/noisy pixels
#
# A robust z threshold of **12 per module** is retained because threshold scans
# show a stable, small intersection between the two independent runs: 94
# persistent mean-hot pixels and 37 persistent noisy pixels outside the virtual
# beam stop, with 103 unique pixels. A lower threshold of 8 would mask 214
# pixels and begins to include powder-ring/sample features; thresholds of 15–20
# miss clear detector-fixed outliers.

# %%
threshold_scan = []
for threshold in (8, 10, 12, 15, 20):
    eligible = (q_radius > BEAMSTOP_Q_MAX) & (existing_mask == 0)
    persistent_hot = (
        (stats[19]["mean_z"] >= threshold)
        & (stats[47]["mean_z"] >= threshold)
        & eligible
    )
    persistent_noisy = (
        (stats[19]["std_z"] >= threshold)
        & (stats[47]["std_z"] >= threshold)
        & eligible
    )
    threshold_scan.append(
        (threshold, int(persistent_hot.sum()), int(persistent_noisy.sum()), int((persistent_hot | persistent_noisy).sum()))
    )
threshold_scan

# %%
eligible = (q_radius > BEAMSTOP_Q_MAX) & (existing_mask == 0)
persistent_hot = (
    (stats[19]["mean_z"] >= ROBUST_Z_THRESHOLD)
    & (stats[47]["mean_z"] >= ROBUST_Z_THRESHOLD)
    & eligible
)
persistent_noisy = (
    (stats[19]["std_z"] >= ROBUST_Z_THRESHOLD)
    & (stats[47]["std_z"] >= ROBUST_Z_THRESHOLD)
    & eligible
)
beamstop = q_radius <= BEAMSTOP_Q_MAX
persistent_abnormal = persistent_hot | persistent_noisy

# %% [markdown]
# ## 5. Proposed mask and visual review
#
# Mask convention: 0 = good, 1 = virtual beam stop/corner, 2 = bad. Existing
# nonzero mask values are preserved. The new beam stop is assigned 1 and the
# persistent hot/noisy pixels are assigned 2.

# %%
final_mask = existing_mask.astype(np.uint8).copy()
final_mask[beamstop & (final_mask == 0)] = 1
final_mask[persistent_abnormal] = 2

summary = {
    "existing_nonzero": int(np.sum(existing_mask != 0)),
    "beamstop_q_max": BEAMSTOP_Q_MAX,
    "beamstop_pixels": int(beamstop.sum()),
    "persistent_hot_pixels": int(persistent_hot.sum()),
    "persistent_noisy_pixels": int(persistent_noisy.sum()),
    "persistent_abnormal_union": int(persistent_abnormal.sum()),
    "final_good_pixels": int(np.sum(final_mask == 0)),
    "final_masked_pixels": int(np.sum(final_mask != 0)),
}
summary

# %%
extent = renderer.frame_extent(pixel_unit=True)
panels = [
    (existing_mask != 0, "Existing mask"),
    (beamstop, f"Virtual beam stop: q ≤ {BEAMSTOP_Q_MAX:g}"),
    (persistent_hot, "Persistent mean-hot (z ≥ 12)"),
    (persistent_noisy, "Persistent noisy (z ≥ 12)"),
    (final_mask != 0, "Proposed final mask"),
    (stats[47]["mean_z"], "Run 47 mean robust z"),
]
fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharex=True, sharey=True)
for axis, (values, title) in zip(axes.flat, panels):
    vmax = 20 if "robust" in title else 1
    vmin = -2 if "robust" in title else 0
    image = renderer.render(np.asarray(values).ravel().astype(float))
    axis.imshow(image, origin="lower", extent=extent, cmap="magma", vmin=vmin, vmax=vmax)
    axis.set_title(title)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Save full-resolution and bin4 detectors
#
# Saving is deterministic and refuses to overwrite an unrelated detector
# silently. The bin4 geometry averages 4×4 coordinates, sums factors, and marks
# a binned pixel bad if any constituent pixel is non-good.

# %%
from copy import deepcopy
from spb_pipeline.reconstruction.detector import make_bin4_detector

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
masked_detector = deepcopy(detector)
masked_detector.mask = final_mask.ravel()
masked_detector.write(OUTPUT_DETECTOR, overwrite=True)
make_bin4_detector(OUTPUT_DETECTOR, OUTPUT_BIN4, force=True)

parameters = {
    "inputs": {
        "run_info": str(RUN_INFO),
        "detector": str(DETECTOR),
        "statistics_runs": {"19": "silver behenate calibration", "47": "Au-bipyramid sample"},
        "sampled_hit_frames_per_run": SAMPLE_FRAMES,
    },
    "parameters": {
        "beamstop_q_max": BEAMSTOP_Q_MAX,
        "robust_z_threshold": ROBUST_Z_THRESHOLD,
        "hot_pixel_rule": "mean robust z >= threshold in both runs",
        "noisy_pixel_rule": "std robust z >= threshold in both runs",
        "dead_pixel_rule": "preserve supplied detector mask; sparse processed data are unsuitable for nonpositive-fraction detection",
    },
    "summary": summary,
    "outputs": {"full": str(OUTPUT_DETECTOR), "bin4": str(OUTPUT_BIN4)},
}
(OUTPUT_DIR / "detector_mask_v02_parameters.json").write_text(json.dumps(parameters, indent=2))
print(json.dumps(parameters, indent=2))
print(emcfile.detector(OUTPUT_DETECTOR))
print(emcfile.detector(OUTPUT_BIN4))

# %% [markdown]
# ## Conclusion
#
# Both investigated causes matter:
#
# 1. The failed reconstruction mixed ignored/calibration silver-behenate runs
#    16 and 19 with sample run 47. This is the primary cause and those runs must
#    not be reconstructed together.
# 2. The original detector mask has no central beam-stop exclusion. The intense
#    low-q core and a small set of persistent detector-fixed anomalies can bias
#    Poisson EMC. The proposed mask corrects these issues while preserving the
#    supplied structural mask.
#
# The next reconstruction should use homogeneous Au-bipyramid sample runs with
# compatible experimental conditions and `detector_mask_v02_bin4.h5`. Run 47 is
# short, so it should preferably be combined with matching neighboring sample
# runs (for example 45–47 after confirming the desired laser grouping), not
# with geometry runs.
