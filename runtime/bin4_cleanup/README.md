# p010572 native detector cleanup, CNI-146

For the static per-sample release, see [the v2 loading and reproduction guide](UNIONS.md). The pulse-scoped v1 workflow is documented below.

The reviewed release is `/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/env/assets/results/bin4_cleanup/v1`. Its unit of use is a cohort and pulse scope. Look up the scope in `routes.csv`, read the corresponding `datasets/<scope>/selection.parquet`, and keep the sibling `detector.h5`. For native work use `detectors/<scope>/detector_bin1.h5`. Keep the detector directory tree together. Each native file has its own complete mask and relative HDF5 links to the immutable coordinates, corrections and scalars in `detectors/native_geometry.h5`. Each derived bin4 file is standalone. The scope is valid for the observed runs, sample and pulses in the coverage table. There is no newly excluded native pixel common to every scope.

| Sample | Indexed runs | Retained frames | Distinct native sites flagged across scopes | Added bin4 cells per scope, all radii | Bin4 photon loss, all radii | Bin4 photon loss, 40–400 |
|---|---:|---:|---:|---:|---:|---:|
| Au bipyramids 20–70 | 118 | 94,060 | 1,070 | 184–209 | 1.223% | 0.334% |
| Au bipyramids 30–100 | 128 | 155,973 | 1,839 | 234–253 | 1.237% | 0.210% |
| Au-Pd core-shell nanorods | 87 | 432,696 | 1,894 | 191–210 | 1.846% | 0.475% |
| Au spheres | 49 | 207,409 | 1,366 | 159–175 | 2.022% | 0.452% |
| Polystyrene diffraction | 6 | 519 | 4 | 4 | 0.097% | 0% |
| Silver behenate geometry tests | 7 | 2,196 | 1 | 0–1 | 0.008% | 0% |
| Silver nanocube geometry test | 1 | 5,038 | 61 | 42–44 | 0.168% | 0.103% |

## Coverage and provenance

All 897,891 indexed rows in `emc/db.parquet` join one-to-one on run, run-local EMC ID and canonical frame ID to the per-run processed metadata. Run-local offsets span each complete file contiguously. Canonical IDs equal `(train_id << 12) | pulse_id`. All 396 nonempty runs have matching bin1 and bin4 files. The 447 run/sample labels agree with the experiment log. Of the 51 runs without measurements, 46 are labeled “No sample” (42 dark runs, three DAQ tests, one diffraction run with HV off). Run 74 has two zero-row EMC files. Runs 17, 113, 303 and 371 lack reduced files, with log comments “Ignore”, shutter closed, beam down and no sample respectively. The inventory includes the acquisition type, log comments, processed-metadata availability and any unknown conditions.

The configured calibrated native geometry is `geom/det_260626_v3.h5`. Native photon measurements are `emc/rNNNN.emc`. Both are relative to the p010572 beamtime root. The exporter reads REDU hit-flag indices in acquisition order, rounds calibrated values with `clip(rint(frame / adu_per_photon - 0.3), 0, None)` and records nonnegative integer photons. The proposal configuration sets one ADU per photon. This release starts with those stored native measurements. Source hashes cover both levels, normalized metadata, original v3 geometry, prior leads, comparison selections, diagnostic model inputs and the maintained transformation.

## Native evidence and validation scope

Every originally usable native site (997,528 of 1,048,576) and coarse cell (55,367 of 65,536) participated in the full-area scan. Native occupancy and counts are in `native/<cohort>.npz`, indexed by native pixel ID. Fewer than three valid adjacent ASIC pixels precludes an isolation test. Unlit, low-statistics and unreplicated sites have unvalidated defect status. For example, only 364,024 good native sites recorded a photon in polystyrene. These measurements do not identify dead pixels reliably or establish an electronics cause. The search targets recurrent isolated multiphoton signals and has limited sensitivity to weak single-photon offsets and spatially smooth biases.

A native event requires at least three photons and a peak at least three times (one plus the maximum usable immediate neighbor), with at least three usable neighbors on the same 64 × 64 ASIC. The low-signal controls are frames at or below **their own run's median** original 40–400 photon count. The sparse run/pulse tables preserve isolated-event counts at all intensities and in the control half. Within each sample, alternate sorted runs form discovery and confirmation folds. The single nanocube run uses alternate sorted trains and has only within-run validation. The same prespecified recurrence criteria must pass both folds. Run-level evidence, including zero events, is in `native_run_evidence.parquet`. A broad mask records recurrence across a cohort's acquisition conditions. Individual frames can be quiet at the site.

- A broad site requires ≥8 low-signal events per fold, a rate ≥0.0005, smoothed count ratio ≥12 to the local median, evidence in ≥3 runs (capped by the available fold size), ≥6 pulse IDs, and at most one quarter of events in the largest pulse. Ratios add one to both counts.
- A pulse-specific site requires ≥8 low-signal events in that pulse per fold, rate ≥2% among low-signal frames at the pulse, at least one quarter of the site's low-signal events there, and recurrence in ≥2 runs where available. Pooled and pulse-matched native spatial ratios must each reach 8. The per-scope native mask combines confirmed broad sites with the matching pulse sites.
- `native_candidates.parquet` includes the rules' per-fold scores and single-fold failures. `prior_lead_review.parquet` has 278 rows per cohort, including zero-event coarse leads and confirmed native contributor counts. The native tests confirmed contributors to 239 of the earlier 278 bp30 cells in bp30. Neither the old coarse exclusions nor failed leads are carried forward by default.

One of the 16 contributors to bin4 site 39,630, native pixel 634,043, passed at pulse 528 in all four gold cohorts. In bp30 it produced 87 isolated events in 340 low-signal frames at pulse 528. The other pulse positions produced zero such events in bp30. `site39630.csv` includes each contributor and both denominators for all seven cohorts. Small control denominators limit inference at that pulse.

## Derivation and exposure

In C-order the native array is (16 modules, 512 rows, 128 columns). Reshape to (16, 128, 4, 32, 4) and reduce the two length-four axes. `bin1_to_bin4.npy` gives the coarse ID for every native contributor. The maintained `spb_pipeline.reconstruction.detector.make_bin4_detector` averages coordinates, sums normalized native correction factors, copies detector distance and Ewald radius, and marks a coarse cell bad if **any** of its 16 native sites is excluded. On disk, native corrections average 1 and coarse corrections average 16. The normal EMC reader normalizes the latter to mean 1. Every derived coordinate and correction array and both scalars matched the beamtime bin4 file exactly. The baseline derivation also reproduced its complete mask. All previous mask classes are preserved.

A newly partial bin loses all 16 contributors' counts and exposure in bin4. Its remaining good native contributors stay usable in bin1. For **every indexed frame**, direct sparse accumulation from the native export matched the stored bin4 values, including zero cells. Consequently the original bin4 files can be reused by selecting exactly the surviving columns. There is no fractional exposure approximation or rewritten photon payload. The worker further restricts the common support in each batch to native radii 40–400 inclusive. It applies the same boolean vector to photons, coordinates and corrections before projection.

## Frame decisions and costs

Every frame has native and coarse photon losses, cleaned annular counts, occupied sites, peak intensity, isolated-event counts, and row/column diagnostics in `coverage.parquet`. Reject an empty surviving annulus, or ≥50% annular loss leaving ≤10% of the original run median. Two independent full-area rules flag ≥8 surviving isolated peaks carrying at least half the surviving photons, or ≥3 isolated electronics-aligned strips carrying ≥60% of occupied sites along one orientation. A strip has at least 14 of 16 sites lit on a bin4 ASIC line with at most two sites lit on each flanking line. An isolated frame peak requires ≥8 counts and ≥4 × (one plus its original local maximum). The residual count measures original peaks whose center survives the mask.

All 897,891 frames were retained. No frame lost half its annular photons. The largest annular frame loss was 25.76%, in rods. Up to eight isolated strips occurred in one frame, but none met the dominance rule. At most five isolated peaks survived in any frame. The earlier majority-loss rule alone could not measure either structural failure mode. Residual full-area isolated peak events fell from 258,030 to 51,635. Bright scattering and rare classes are not rejection criteria.

`conditions.csv` reports retention, photon and support losses, intensity quantiles and residuals separately by sample, run, pulse, pump state and experimental variables. It keeps missing values as “unknown” and groups pulse energy in 100 µJ intervals. Intensity bins split each cohort at its median, 90th and 99th percentiles. `radial.parquet` reports per-scope native and coarse photon and support costs. `radial.csv` weights site counts by exposed frames before pooling within a cohort. At 320–360, bp30 loses 2.95% of coarse photons versus 5.33% with the earlier mask. At 800–840 it loses 14.07%. Aggregate annular loss is insufficient for high-radius analysis.

`frames.png` pairs measured patches and top-percentile bright controls under identical scales. `figure_frames.csv` identifies every example. `averages.png` compares measured count/exposure averages for the same original G4 winners at pulse 528 with angles held fixed. The 123 paired hits span four gold cohorts. For bp30 the comparison uses model 1323. For each other cohort it uses the most frequent G4 winner at that pulse. Angles were determined on the original support. Control and calibration groups have no corresponding expanded G4 registries. No structural populations were refitted.

## Loading

From the checkout root, activate the shared project environment with `source runtime/tsne_2d_emc/env.sh` and use `.venv/bin/python`. The selection includes condition metadata, canonical identity, native and derived fingerprints. `PatternSource` checks the derived fingerprint and refuses incompatible radii or mismatched detector overrides.

```python
from pathlib import Path
import polars as pl
from xfel10572.emc_source import PatternSource

release = Path("assets/results/bin4_cleanup/v1")
route = (
    pl.read_csv(release / "routes.csv")
    .filter((pl.col.cohort == "bp30") & (pl.col.pulse_id == 528))["scope"]
    .item()
)
selection = release / "datasets" / route / "selection.parquet"
worker = PatternSource(selection)
ids = pl.read_parquet(selection, columns=["frame_id"]).head(16)
photons, detector, frame_ids = worker.read(ids)
```

Process each distinct scope as its own batch. The production loader and GPU likelihood were exercised on every one of the 931 combinations, with 5,587 probes selected across pump states, intensity and sample. Each probe matched the direct source row at every surviving column and returned finite likelihood under a positive reference model. `validation/worker*.parquet` lists IDs, scores and worker support. `detectors/detectors.json` records each pair of fingerprints and both sets of added IDs. `release.json` records the release identity, source and artifact hashes. Keep the existing CNI-143 dataset and CNI-144 `bin4_detector/v1` file for reproducing the earlier bp30-only result.

## Reproduction on the project cluster

Use the project uv environment and shared assets link from the checkout root. Choose a fresh version directory. The inventory refuses to overwrite an existing version. Keep the SLURM output within that directory.

```bash
set -eu
source runtime/tsne_2d_emc/env.sh
export XFEL_BIN4_RELEASE_DIR=assets/results/bin4_cleanup/reproduction
for stage in inventory profile native evidence detectors datasets report review figures; do
    .venv/bin/python "runtime/bin4_cleanup/${stage}.py"
done
mkdir -p "$XFEL_BIN4_RELEASE_DIR/validation"
sbatch --wait --output="$XFEL_BIN4_RELEASE_DIR/validation/gpu-%A_%a.log" runtime/bin4_cleanup/worker.sh
.venv/bin/python runtime/bin4_cleanup/seal.py
```

The native detector files are validated before the scoped bin4 derivations start. Fingerprints identify the specific serialized release. Parquet group order or serialization metadata may differ between builds. Compare sorted identities, mask arrays, geometry, photon counts and scopes for scientific reproducibility.

## Proposed addition to the project description

CNI-146 reviewed the indexed p010572 dataset at `assets/results/bin4_cleanup/v1`. Use `routes.csv` to select the cohort/pulse-specific bin1 detector and derived bin4 selection for these 396 runs. `release.json`, `cohorts.csv`, `conditions.csv` and `radial.csv` document validation and signal costs. Small calibration cohorts and poorly illuminated native sites have limited evidence. Fixed-assignment diagnostics do not establish refitted populations. CNI-143/144 remain bp30-specific historical products.
