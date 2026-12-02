# XFEL10572 classification after excluding 388 confirmed ASIC-72 frames

All five cumulative generations completed for each of the four gold cohorts. Each generation contains a finite winning likelihood, a model assignment and an inherited embedding coordinate for every one of the 889,758 retained gold frames. The approved v2 native and bin4 masks were used throughout. All 7,745 retained control frames contributed to separate run-resolved profiles.

## What happened to the two patches in bp20 model 245?

The eight confirmed events in CNI-148 training shard 30 are absent. The other 2,931 frames kept their original order. At the two published patch locations, mean intensity relative to the surrounding same-radius reference fell from **2.248 to 0.948** in refit slot 245. The apertures are radius-six disks at opposite offsets of 24 rows and 45 columns from the image center. Both disks give the same ratio to three decimals. Across all eight refitted shard models the combined ratio ranges from 0.792 to 1.001. The bright excess at the original locations disappeared under this refit.

Matching by frame ID, 347 of the 456 original G4 winners for model 245 belong to the same refitted class. That class also has slot number 245 and contains 424 frames. The overlap covers 76.1% of the original class and 81.8% of the new class. All 347 shared winners were in training shard 30. None of the 19 original winners outside that shard won refit slot 245. The other 109 original winners spread over 38 classes, with 55 in slot 242. The population match is strongest on training data.

Other localized intensity remains. In the matched model, the maximum pixel excess above its 3 × 3 median within projected radii 12–77 increased from 3.66 to 7.60 in units of annular mean intensity. The 347 shared frames contain 1,240 ASIC-72 photons among 109,381 measured annular photons, 21 isolated peaks and zero isolated strips. These summaries do not establish the origin of the largest residual. Fitting can change orientations and class membership as well as model intensity.

## Classification agreement on matched frames

Each sample registered all attempted models at every generation. Cumulative totals were 256, 768, 1,280, 1,792 and 2,304. Occupancy counts below include classes with at least one winning frame. The adjusted Rand index compares the two partitions of the same retained frames independently of model numbering. It equals one for identical partitions and is centered on zero for chance agreement.

| Sample | Retained frames | CNI-148 G4 occupied | Refit G4 occupied | G4 adjusted Rand | Pump on / off / unknown |
|---|---:|---:|---:|---:|---:|
| Au bipyramids 20–70 | 93,957 | 2,221 | 2,209 | 0.237 | 30,739 / 63,218 / 0 |
| Au bipyramids 30–100 | 155,867 | 2,283 | 2,293 | 0.087 | 58,584 / 97,274 / 9 |
| Au–Pd rods | 432,620 | 2,301 | 2,297 | 0.042 | 161,603 / 264,214 / 6,803 |
| Au spheres | 207,314 | 2,204 | 2,172 | 0.067 | 66,517 / 134,946 / 5,851 |

Final occupancy stayed close to baseline while individual memberships changed substantially, especially for rods. Each sample and generation used its own embedding. The `matched-averages.pdf` comparisons use shared frame populations and a common intensity scale within each image pair. `overlays.pdf` shows run, pulse, pump fraction and brightness on the new embeddings. Unknown pump values remain explicit in the condition tables. These overlays describe acquisition conditions within classes and do not estimate a pump effect.

## Exclusion cost and remaining flags

The frame cut removed 1,057,576 annular photons and 7,381,168 pixel-frame exposures. Applying the permanent v3 mask to the full v2 index would instead remove 4,645,996 photons and 182,193,164 pixel-frame exposures. Among retained frames, the v2 masks restore 3,684,689 ASIC-72 photons and 182,113,856 pixel-frame exposures relative to v3. All 8,986 bright controls and 378 distinct matched controls survived.

All 396 runs still have retained hits. Silver behenate lost its only hit at each of pulse positions 380 and 800. The run-resolved control profiles cover 514 polystyrene, 2,193 silver behenate and 5,038 silver nanocube frames. Across all retained cohorts, 394 frames carry an isolated-strip flag and 36,395 carry an isolated-peak flag. Sixteen other high-ratio ASIC observations from 15 rod frames failed the confirmation criteria. Those frames remain available for inspection.

## Validation and access

All four pilots passed. Slurm recorded 382 successful job or array-task exits across the four pilots, dispatcher, 96 production submissions and final comparison/validation job. No recovery submission was required. Production used immutable revision `ad3e36e`. The independent training audit at `2128fbe` checked all 128 G0 shards and 2,048 follow-up neighborhoods. Every follow-up fit used 8,000 distinct retained frames. No rejected ID was present.

Final job `26084749` validated all 20 sample-generations, including registry IDs, occupancies, frame order, finite likelihoods, embedding coordinates, representative measured-frame previews and safe viewer exports. The viewer was exercised headlessly. An independent SHA-256 reread verified all 11,138 files in `artifacts.sha256`. Its digest is `6c85887d124b1cd6dfbd7cb2a5e911e87b95fc505690d254f9576a97c4bb9e89`.

The shared root is `assets/results/tsne_2d_emc/cleanup-v2-reject388-r40-400/`. Open the viewer from the project checkout with the shared assets and locked uv environment linked.

```bash
source runtime/tsne_2d_emc/env.sh
.venv/bin/marimo run runtime/tsne_2d_emc/viewer.py -- --results-root assets/results/tsne_2d_emc/cleanup-v2-reject388-r40-400
```

| Within the shared root | Contents |
|---|---|
| `<sample>/selection.parquet`, `detector.h5`, `detector_bin1.h5` in the same folder | Ordered retained identities, original EMC offsets, v2 corrected counts and detector pair |
| `<sample>/iter000N/max_loglikeli.parquet`, `loglikeli/cl.h5` within the generation | Winning likelihoods, runner-up, model IDs, CLCC and model/frame embeddings |
| `<sample>/model_registry/`, `<sample>/iter000N/quality.parquet`, `occupancy.csv` within the generation | Accepted images, quality flags and full occupancy including empty models |
| `generation-comparison.csv`, `<sample>/iter000N/matched_classes.parquet` | All 20 generation comparisons and frame-overlap counts |
| `model245.png`, `model245-contrast.csv`, `model245-populations.csv` | Fixed-aperture images, contrasts and matched G0/G4 populations |
| `excluded.parquet`, `coverage.parquet`, `conditions.csv`, `<control>/radial_by_run.csv` | Full exclusion evidence, original coverage, condition counts and measured control profiles |
| `inputs.json`, `jobs.jsonl`, `slurm-accounting.psv`, `artifacts.sha256` | Frozen inputs and selection hashes, exact commands and dependencies, completion accounting and artifact checksums |

The adjacent `README.md` gives measured-frame loading and reproduction commands. The project-description update is supplied as a separate draft.
