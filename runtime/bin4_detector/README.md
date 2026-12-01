# p010572 bin4 detector with the bp30 defect mask

The shared release is `assets/results/bin4_detector/v1/det_260626_v3_bin4_bp30mask_v1.h5`. Project `assets/` resolves to `/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/env/assets`. The adjacent `manifest.json` lists all 278 added native pixel IDs, input and output SHA-256 digests, the exact 128 runs and the bounded scoring result.

The beamtime source is `/gpfs/exfel/u/scratch/SPB/202601/p010572/geom/det_260626_v3_bin4.h5` (SHA-256 `d8ab2bf8eed39a6c070810e00e80d8d2657547e98c181cea7f940eb77ab211ed`). The released file is byte-identical to CNI-143's dataset-local detector (SHA-256 `863450835186a0412de6527c7395ab4fbb101fc9b65db2894cca29fbeca9ecde`). The only changed bytes relative to the source are 278 transitions from 0 (good) to 2 (bad) in the contiguous uint8 mask, at the IDs flagged in `pixel_scores.parquet`. Both files contain only those two classes. All 10,169 prior exclusions are preserved, for a total of 10,447. The 65,536 detector rows retain their source order. The float64 vectors `qx`, `qy`, `qz`, `corr`, the scalars `detd` and `ewald_rad`, and all HDF5 metadata are byte-preserved. Radius selection and real-pixel projection happen at read time.

## Evidence and limits

CNI-143 revision `9d7efea` documents the discovery rules in `runtime/bp30_cleanup/README.md`. The evidence covers 155,973 expanded bp30 hits in p010572 runs 153–158, 167–253, 257–270, 274–284 and 288–297. Recurrent local excess or isolated peaks met the same thresholds in both even and odd runs among weak hits. Thresholds were selected on this cohort, so the parity split demonstrates recurrence within the cohort. At site 39,630, all 210 isolated spikes appeared at pulse 528 across 101 runs. The registered bright spot in the 90 model-1323 winners fell by 97.2% in the fixed-angle diagnostic. This supports an intermittent detector-coordinate artifact. Its electronics origin, any geometric calibration error and the effect on class populations after refitting remain unverified.

Across native radii 40–400 inclusive, support fell from 19,524 to 19,246 sites and photon totals from 931,959,926 to 928,338,776. Pooled photon loss was 0.389%, rising to 5.33% at native radii 320–360. A common mask removes real photons at intermittent sites during quiet periods. Other samples, runs outside this set, sites outside the search annulus, broad smooth artifacts and rare or single-run defects remain unvalidated. CNI-143 retained all frames.

## Select the detector

From the checkout root, source `runtime/tsne_2d_emc/env.sh` and run Python in the project uv environment. With the original expanded selection, pass the detector explicitly:

```python
from pathlib import Path
import polars as pl
from xfel10572.emc_source import PatternSource

selection = Path("assets/results/tsne_2d_emc/expanded-r40-400/bp30/selection.parquet")
detector = Path("assets/results/bin4_detector/v1/det_260626_v3_bin4_bp30mask_v1.h5")
source = PatternSource(selection, minimum_radius=40, radius=400, detector_path=detector)
ids = pl.read_parquet(selection, columns=["frame_id"]).head(16)
patterns, geometry, hit_ids = source.read(ids)
```

Pass these matched outputs to `emcclassify.emc2d.score(patterns, geometry, hit_ids, ...)` or `reconstruct(patterns, geometry, config)`. The reader slices detector rows and photon columns with the same native boolean mask before projection. Excluded measurements contribute neither counts nor exposure to the likelihood. Selections without a cleanup fingerprint retain the beamtime detector and their original 0–350 default radius unless overridden.

For the cleaned selection, use `PatternSource("assets/results/bp30_cleanup_cni143/v1/dataset/selection.parquet")`. Keep its sibling `detector.h5` beside it. The loader requires one non-null selection-wide SHA-256, verifies the sibling, and requires radii 40–400. An explicit `detector_path` on this selection must also match its fingerprint. Use `clean_photons_40_400` for the post-mask totals.

## Reproduce the release

On the project cluster, point the worktree's `assets` and `.venv` links to the shared project assets and locked uv environment. Run from the checkout root. Choose a fresh directory under `assets/results`.

```bash
source runtime/tsne_2d_emc/env.sh
srun -p upex -C H200 -N1 -n1 -c4 --mem=12G -t 00:10:00 \
  .venv/bin/python runtime/bin4_detector/release.py --out assets/results/bin4_detector/reproduction
```

The script verifies the CNI-143 fingerprints including every source run file, checks the entire HDF5 byte stream against the source with the specified mask additions, and writes the reviewed detector under its versioned name. It compares 16 shuffled/sample or high-loss frames from the explicit and fingerprinted loaders against direct EMC reads at every surviving column and scores model 1323 with the production GPU likelihood. The manifest records the frame IDs and score range. CNI-143's separate 309-frame check and matched fixed-angle study are recorded in `assets/results/bp30_cleanup_cni143/v1/validation.json`.
