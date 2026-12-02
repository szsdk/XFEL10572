# Cleaned bp30 bin4 patterns

The reviewed dataset is in shared project storage under `assets/results/bp30_cleanup_cni143/v1/dataset/`. Its two files belong together. `selection.parquet` contains 155,973 retained canonical frames across 128 runs. `detector.h5` contains the corrected bin4 geometry and the combined mask. The source photons remain in the beamtime EMC files. The analysis uses the expanded native-radius 40–400 cohort throughout.

## Evidence and interpretation

The CNI-142 export contains 2,002 generation-4 winning assignments across 36 model IDs and 127 runs. Median intensity is 348 photons in the export and 393 outside it. Each exported `hit_id` maps to the cohort's `frame_id`, agrees with its model, run and run-local `emc_id`, and equals `(train_id << 12) | pulse_id`. Each run file has the expected number of rows and 65,536 columns. Original annular photon totals agree for every row. The fit used training shards and soft assignments. Winning a model in the subsequent likelihood comparison does not establish a hit's weight in the fit.

Pixel 39,630 illustrates the origin of a conspicuous spot. Across the cohort, all 210 isolated spikes there occurred at pulse ID 528, among 695 hits at that pulse position, spanning 101 runs with spikes. The median spike was 32 photons and its brightest immediate good neighbor had median zero. Eleven of 90 winners of model 1323 had at least eight photons there. All eleven were in that model's generation-3 training shard. In 90 distinct controls outside the export, matched on run, pump state and nearest original photon count (maximum difference four), zero reached eight photons. Mean counts at the site were 3.89 and 0.02 per hit respectively. Controls were selected without using the pixel counts. Pulse position was free to vary in matching.

The strongest local contrast peak in model 1323, measured inside model radii 10–78 as intensity divided by the 5 × 5 median plus 0.01, is at radius 67.78. The fixed detector site projects to 67.72. This agreement, recurrence, pulse dependence and training overlap support an intermittent detector-coordinate contribution to that spot. Bin4 data alone cannot identify the underlying electronics or distinguish individual unbinned pixels. Scattering and detector effects may coexist. `model_traces.csv` records source generation, training membership, and recurrent sites for all 36 exported models, including those with no qualifying isolated events.

## Cleanup rule

1. Start with native 3D geometry mask value zero and coordinate norm in [40, 400], inclusive. Pixel IDs are **zero-based columns in the original 65,536-element bin4 vector**, identical across the geometry and all run files. Coordinates in `pixel_scores.parquet` are the unprojected HDF5 qx, qy and qz. For each site use up to eight nearest other good sites within Euclidean distance 6 in these native units (bin4 pitch approximately 4). Require at least three neighbors.
2. Estimate recurrence in the 106,463 frames with at most 500 photons on the original support. This reduces the influence of strong diffraction on site discovery. Evaluate even and odd run numbers separately. Both folds must pass the **same** criterion. The first criterion requires at least three photons at the site in ≥0.1% of weak hits, across ≥8 runs per fold, with its event count plus one ≥16 times the median neighboring count plus one, i.e. `(1 + site_count)/(1 + neighbor_median) >= 16`. The second criterion requires a peak ≥8 photons and ≥4 × (1 + brightest immediate neighbor) in ≥0.05% of weak hits across ≥8 runs per fold. The first rule identified 264 sites, the second 47, with 33 in common. Thresholds were chosen after inspecting this cohort. The parity split establishes recurrence across runs, not independent predictive accuracy.
3. Set the union of 278 sites to mask value 2 in a copy of the original detector. Apply it to **every** bp30 frame. The worker accepts one common detector per batch. A shared mask sacrifices any real photons at intermittent sites during their quiet periods. Both photon columns and detector rows are sliced in native order before real-space projection. Each fitted likelihood omits excluded sites.
4. Reject a frame if ≥50% of its original annular photons land on confirmed sites. No frame met this rule. The largest loss was 18.37%, the minimum remaining count was 190, and at most three isolated peaks occurred in any original frame. These diagnostics support retaining all frames. They have limited sensitivity to broad smooth corruption, contamination outside the annulus and rare single-run defects. For example, 1,218 isolated events at site 63,305 spanned only ten runs. The shared mask leaves that site available.

## Validation and bias

| Quantity | Original | Clean |
| --- | ---: | ---: |
| Measured frames | 155,973 | 155,973 |
| Good sites in reconstruction annulus | 19,524 | 19,246 |
| Annular photons | 931,959,926 | 928,338,776 |
| Original isolated peak events on available sites | 17,836 | 3,751 |
| Same events in exported hits | 305 | 31 |

The additional mask covers 1.42% of the original annular support and 0.42% of the full vector. The full detector originally contained 10,169 masked sites and now contains 10,447. Pooled photon loss was 0.389%. Median and 95th-percentile per-frame losses were 2.40% and 6.34%. Weak exported hits had a median loss of 3.50%. Frame representation was preserved across all conditions. Pooled losses were 0.387% pump-off and 0.391% pump-on. The nine unknown-state hits lost 1.84%. Individual runs lost 0.265–1.91% pooled. Median losses also depend on pulse position, reaching 5.52% at pulse 652. All pulse-energy entries were NaN, limiting energy-specific checks.

The original 40–80 native-radius band retained all 728,044,876 photons. The 320–360 band lost 5.33%, so pooled retention overstates preservation at some larger angles. One bright control retained 110,230 of 110,464 photons. On 309 shuffled hits, including matched examples, controls and a seeded sample, the direct EMC file and the worker returned identical counts at every surviving site. The projected detector, frame IDs, clean totals and a viewer rendering also matched. For a matched model-space check, each of the 90 winners of model 1323 was aligned to the original model once. The diagnostic maximizes the count-weighted log of the normalized, detector-corrected model rate over 360 in-plane angles at 1° spacing, with bilinear interpolation and a rate floor of 1e-8. Both means use those same angles and hits. Photon counts and detector-corrected exposure are accumulated separately with bilinear weights on the model grid. At the registered spot (row 56, column 144), the mean fell from 3.415 to 0.095 photons per corrected exposure (97.2%). This compares supported measurements at the same model location after excluding the detector sites. The angles were fitted on the original support and may reflect the artifact. The effect on class populations after a full refit remains unmeasured.

## Load the dataset

From this checkout, use the project's shared `assets` and locked uv `.venv`. In a new worktree that lacks these links, point them at `/home/szsdk/projects/p10572/XFEL10572/assets` and `/home/szsdk/projects/p10572/XFEL10572/.venv`. The maintained `spb_pipeline.db` module is on the path configured by the existing environment script.

```bash
source runtime/tsne_2d_emc/env.sh
.venv/bin/python - <<'PY'
from pathlib import Path
import polars as pl
from xfel10572.emc_source import PatternSource

dataset = Path("assets/results/bp30_cleanup_cni143/v1/dataset")
selection = dataset / "selection.parquet"
source = PatternSource(selection)
ids = pl.read_parquet(selection, columns=["frame_id"]).head(16)
patterns, detector, hit_ids = source.read(ids)
assert patterns.shape == (16, 19246)
PY
```

Pass the returned sparse patterns and matching detector to the project's EMC reconstruction or scoring functions. `source(path_to_frame_ids_parquet)` loads an existing training shard. Instantiate the source on the **full cleaned selection**, which carries the checked SHA-256 of its sibling geometry. Preserve that column and copy both files together if preparing a new workflow root. The reader also accepts the expanded workflow's explicit `radius=400, minimum_radius=40`. Original intensity features retain their source names. Use `clean_photons_40_400` for the post-mask total. Columns prefixed `original_g4_` describe the prior reconstruction.

## Reproduce and inspect

The original cohort and assignment inputs are in `assets/results/tsne_2d_emc/expanded-r40-400/bp30/`. The diagnostic export is `assets/results/tsne_2d_emc_viewer/bp30/iter0004/selection.parquet`. All 128 source EMC files, the index, geometry, cohort, assignments and export have SHA-256 fingerprints in `source_sha256.json`. To reproduce in a fresh shared output directory, run from the checkout root:

```bash
source runtime/tsne_2d_emc/env.sh
out=assets/results/bp30_cleanup_cni143/reproduction
.venv/bin/python runtime/bp30_cleanup/measure.py --out "$out" &&
.venv/bin/python runtime/bp30_cleanup/build.py --out "$out" &&
.venv/bin/python runtime/bp30_cleanup/validate.py --out "$out"
```

Beside `dataset/`, `rejected.parquet` is the empty exclusion table with the same decision schema. `pixel_scores.parquet` records both run-fold scores, criteria and mask membership for every original annular site. `run_pixels.parquet`, `isolated_peaks.parquet` and `frame_scores.parquet` retain the counts behind the decisions. `condition_losses.csv`, `pulse_losses.csv` and `radial_support.csv` quantify signal loss by condition and radius. `validation_pairs.parquet`, `site_pulse_events.csv`, `model_traces.csv`, `validation.json` and the three PNG figures reproduce the examples. `fixed_angles.csv` records the model-space comparison angles. Remaining isolated-event counts track original flags on surviving sites using the original neighborhood definition.
