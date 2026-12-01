# p010572 static sample masks · CNI-146 v2

Use one selection per sample for all its indexed runs and pulses. The shared release is `/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/env/assets/results/bin4_cleanup/v2`. Each sample has a standalone native `detectors/<sample>/detector_bin1.h5`, a standalone derived `detectors/<sample>/detector.h5`, and `datasets/<sample>/selection.parquet` with its fingerprint-checked sibling `detector.h5`.

| Sample key | Indexed frames | Broad bin1 sites | Union bin1 sites | Newly excluded bin4 cells | 40–400 photon loss v1 → v2 | 40–400 support loss v2 |
|---|---:|---:|---:|---:|---:|---:|
| bp20 | 94,060 | 214 | 1,070 | 939 | 0.334% → 2.016% | 1.936% |
| bp30 | 155,973 | 280 | 1,839 | 1,590 | 0.210% → 2.568% | 2.981% |
| rods | 432,696 | 225 | 1,894 | 1,653 | 0.475% → 3.774% | 3.268% |
| spheres | 207,409 | 184 | 1,366 | 1,205 | 0.452% → 2.943% | 2.428% |
| polystyrene | 519 | 4 | 4 | 4 | 0% → 0% | 0% |
| agbe (silver behenate) | 2,196 | 0 | 1 | 1 | 0% → 0% | 0% |
| agcube (silver nanocube) | 5,038 | 49 | 61 | 53 | 0.103% → 0.104% | 0.087% |

Columns for sites and cells count additions over the original v3 masks across the full detector. The bin1 union includes the broad sites. The samples retain their original labels, preparation and experimental conditions in the selections.

## Load a mixed-pulse batch

From the checkout root, source `runtime/tsne_2d_emc/env.sh` and use the shared project `.venv/bin/python`.

```python
from pathlib import Path
import polars as pl
from xfel10572.emc_source import PatternSource

sample = Path("assets/results/bin4_cleanup/v2/datasets/bp30")
selection = sample / "selection.parquet"
worker = PatternSource(selection)
ids = pl.read_parquet(selection, columns=["frame_id", "pulse_id"]).group_by(
    "pulse_id"
).agg(pl.col.frame_id.first()).select("frame_id")
photons, detector, frame_ids = worker.read(ids)
```

The same `worker` serves any frame IDs in this sample selection. Load a separate worker for each sample. `clean_photons_40_400` gives the counts on the returned detector. Keep the datasets and detectors directories in their release-relative positions so the sibling link resolves. Each native file includes all its geometry and correction datasets.

## What the union costs

All **897,891** frames pass the recomputed rejection rules. All 235 observed pulse IDs are present, including all 4,035 frames at pulse 528. The union removes 121,475,383 of 3,977,286,777 recorded annular photons, 106,138,061 more than v1. This includes genuine photons in cells whose defect is quiet at another pulse. Residual full-area isolated peak events fall from 51,635 in v1 to 37,376 in v2 (258,030 before cleanup). At native radii 320–360, bp30 photon loss rises from 2.95% to 5.97%. At 800–840 it rises from 14.07% to 14.45%.

`coverage.parquet` records per-frame scores, count losses, decisions, identity, both geometry fingerprints and conditions. `datasets/<sample>/rejected.parquet` records excluded frames with the same schema. The original annular-empty, severe-loss, stripe and widespread-spike rules are documented in the v1 guide. No frame lost half its annular photons. The largest annular frame loss was 33.33%, in rods.

- `comparison.csv` pairs v1 and v2 on identical frames and totals removed photons, excluded site-exposures and residuals by sample, run, pulse and pump state. A site-exposure is one detector site in one frame. It includes both full detector levels and the worker annulus. Delta columns give v2 minus v1.
- `radial_comparison.csv` reports both versions at both detector levels in 40-unit native-radius bins. `radial_comparison.png` plots the coarse photon cost. `conditions.csv` and `cohorts.csv` include intensity, losses, support and retention. Unknown metadata stays explicit.
- `native_evidence.parquet` lists the confirmed native contributors with their discovery/confirmation scores, cohort and originating pulse (`-1` denotes broad evidence). `native_run_evidence.parquet` and `prior_lead_review.parquet` retain the run-level evidence and assessment of the earlier 278 bp30 leads. Sparse illumination limits sensitivity in controls. Nanocube evidence comes from train folds within one run.
- `frames.png` shows paired measured patches and bright controls. `averages.png` compares the same pulse-528 G4 winners on original and union support for the four gold cohorts. Frame IDs and angles are recorded in `figure_frames.csv` and `fixed_angles.csv`. The averages use fixed assignments and orientations. They do not measure changes in refitted populations.

## Derivation, validation and index boundary

Each union was computed independently from the confirmed v1 native candidates and cross-checked against the deduplicated IDs in every v1 detector scope routed to that sample. The pulse of origin stays in the evidence table. v2 applies the validated sites to every covered pulse by request. All seven native masks were written and checked before deriving bin4. The sole native change is class 0 to class 2 at the union sites.

The maintained `make_bin4_detector` groups each 4 × 4 native block within its module. It averages coordinates, sums correction factors, and excludes the whole coarse cell when any native contributor is bad. Each derived mask equals the union of previously validated coarse exclusions plus the original exclusions. All other fields were checked against beamtime v3. Direct native-to-coarse count equivalence over every indexed frame comes from sealed v1 and its rechecked measurement fingerprints. Selecting only complete good bins removes affected counts and exposure together, so the original photon files remain usable.

The production GPU scorer and loader checked mixed-pulse batches for every sample. The 1,932 probes cover every indexed run, pulse ID and observed pump state within each sample. For each probe, the retained columns matched both a direct bin4 read and the sum of the native contributors. Projected geometry, row ordering, summed counts and finite likelihoods were checked. `validation/worker00.parquet` lists the scored IDs.

The beamtime index and the CNI-147 combined index (`assets/results/run_resolution/v1/db.parquet`) both contain the same 897,891 diffraction hits in 396 runs. CNI-147 added **zero** diffraction-hit measurements outside v2. Its raw-data locators for dark and other acquisitions are a separate inventory. Run 74 has zero REDU00 hits; one alternative REDU02 selection is outside the maintained hit contract. Run 303 has no accessible acquisition or reduction to validate. `runs.csv` includes the CNI-147 outcome for each of the 51 remaining metadata runs. `outside_coverage.parquet` records the anti-join results, with zero rows for this release.

`detectors/detectors.json` records added IDs, contributing v1 scopes and each sample's two SHA-256 fingerprints. `release.json` links the reviewed v1 manifest (including native/binned source checksums), both index fingerprints, the code revision and all v2 product hashes. Use v1 to reproduce its pulse-scoped decisions. CNI-143/144 products apply to the historical bp30-only processing.

## Reproduce from the sealed evidence

Use the project uv environment and a fresh output directory under shared `assets/results/bin4_cleanup`. Run from the checkout root.

```bash
set -eu
source runtime/tsne_2d_emc/env.sh
export XFEL_BIN4_RELEASE_DIR=assets/results/bin4_cleanup/reproduce-union
for stage in union compare_union review; do
    .venv/bin/python "runtime/bin4_cleanup/${stage}.py"
done
srun -p upex -C H200 -N1 -n1 -c4 --mem=24G -t 00:25:00 \
    .venv/bin/python runtime/bin4_cleanup/check_worker.py --sample-union
.venv/bin/python runtime/bin4_cleanup/seal_union.py
```

## Proposed project-description addition

CNI-146 v2 provides one static bin1 union detector, derived bin4 detector and cleaned selection per sample at `assets/results/bin4_cleanup/v2`. Use `datasets/<sample>/selection.parquet` for the 897,891 validated p010572 hits across all observed pulses. `comparison.csv` and `radial_comparison.csv` quantify the extra counts and support removed during quiet pulses. Validation covers the indexed samples and runs in `coverage.parquet`; low-illumination controls and single-run nanocube data have limited defect evidence.
