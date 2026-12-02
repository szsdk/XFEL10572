# Cleaned 2D EMC classification of XFEL10572

All 890,138 retained gold-sample frames received a finite likelihood and a winning model in each of five fresh generations. Each sample registered all 2,304 attempted models by G4. Many frames changed classes relative to the CNI-137 baseline. The clearest agreement was for the smaller bipyramids, and the weakest was for spheres. The new classifications use a different measured pixel support and a new fit. They do not establish a change in the particles.

## Assignment coverage and agreement

| Sample | Matched frames per generation | Occupied models G0 / G1 / G2 / G3 / G4 | Baseline G4 occupied | G4 adjusted Rand index | Hits in largest overlap per baseline class |
|---|---:|---|---:|---:|---:|
| Au bipyramids 20–70 | 94,060 | 256 / 768 / 1,262 / 1,740 / 2,221 | 2,240 | 0.190 | 26.1% |
| Au bipyramids 30–100 | 155,973 | 256 / 768 / 1,280 / 1,786 / 2,283 | 2,292 | 0.064 | 14.4% |
| Au–Pd core-shell rods | 432,696 | 256 / 768 / 1,280 / 1,792 / 2,301 | 2,303 | 0.034 | 9.3% |
| Au spheres | 207,409 | 256 / 765 / 1,261 / 1,745 / 2,204 | 2,301 | 0.027 | 9.8% |

Attempted and registered counts were 256, 768, 1,280, 1,792 and 2,304 per sample. Zero models failed registration. Each occupied model won at least one frame. The adjusted Rand index compares class membership of pairs of matched frames, accounting for chance agreement. It was lower at G4 than at G0 for all samples. For the last column, we found the largest cleaned-class overlap for each old class, summed those counts and divided by the number of frames. This allows multiple old classes to match one cleaned class. Even after allowing that reassignment, most frame memberships fall outside the largest overlap. Model IDs and t-SNE coordinates have meaning only within their own sample and fit.

## What the masks changed

The same approved sample mask selected the photon columns and likelihood exposure in training and scoring. Within native radii 40–400, the original detector had 19,524 usable pixels. The percentages below use the original recorded photons or original usable pixel-frame exposure as their denominators. The isolated-peak counts come from the approved release's full-detector frame diagnostics. Their radial support differs from the reconstruction annulus.

| Sample | Retained annular pixels | Support removed | Annular photons removed | Photons removed at radii 360–400 | Full-area isolated peaks before → after |
|---|---:|---:|---:|---:|---:|
| bp20 | 19,146 | 1.94% | 2.02% | 5.46% | 25,159 → 5,050 |
| bp30 | 18,942 | 2.98% | 2.57% | 6.17% | 37,969 → 10,314 |
| rods | 18,886 | 3.27% | 3.77% | 6.96% | 92,909 → 12,028 |
| spheres | 19,050 | 2.43% | 2.94% | 6.99% | 100,263 → 8,328 |

Across all seven groups, the annulus retained 3,855,811,394 of 3,977,286,777 recorded photons. No frames were excluded by cleanup. The 396 runs match both frozen indexes by canonical identity, with no newer rows added. All 4,035 retained hits at pulse 528 are included. For shell-by-shell support and count costs, see `bin4_cleanup/v2/radial_comparison.csv` under the shared results directory.

In `matched-averages.pdf`, the three most occupied baseline classes in each sample are paired by their largest frame overlap. Each pair uses a common intensity scale after division by each image's mean over projected radii 10–79. Nine of the twelve pairs have lower peak contrast after cleanup. The contrast is the largest excess over a local 3×3 median at radii 12–77, in units of annular mean intensity. It is sensitive to both detector artifacts and genuine sharp diffraction.

- Sphere rings remain visible, including the 276 frames shared by baseline class 1883 and cleaned class 1014. All three sphere pairs have lower peak contrast.
- In rods, baseline class 1055 has isolated bright spots. Its largest overlap has a peak contrast of 1.65 versus 13.25 before, but shares only 10 of 1,173 frames. That pair gives weak evidence about the effect on the original population. A directional series of bright maxima persists in the 1939/1817 pair (26.36 → 25.07), at a different in-plane angle. Its origin cannot be determined from those averages alone.
- The bp20 examples share 63–80% of their baseline hits. Two retain localized bright features. Contrast rises from 0.92 to 2.76 in the third pair (411/355). The bp30 overlaps are smaller, ranging from 43/566 to 208/512.

The measured-data diagnostics establish a reduction in isolated peaks. The matched classes also reflect changes in photon-based fluence, likelihood exposure and neighborhood membership. Both workflows use the same seed schedule, but data-dependent stochastic fitting can amplify small changes. This comparison does not isolate a causal effect of masking on class populations.

## Conditions and controls

The G4 overlays show per-class median run, pulse position and cleaned photon count, plus the pump-on fraction among known pump states. Point size follows occupancy. The rod and sphere maps contain regions with later median pulses. The pump overlay shows mixed states across much of each map. Unknown pump labels remain in the assignment tables (0 bp20, 9 bp30, 6,805 rods and 5,853 spheres). A few very bright classes dominate the linear brightness color scale. The full values and counts by condition are available in the G4 tables. These descriptive overlays cannot separate pump effects from differences in run, pulse or intensity.

| Control | Frames | Runs | Annular photons retained | Annular photon loss |
|---|---:|---:|---:|---:|
| Polystyrene | 519 | 6 | 1,155,736 | 0% |
| Silver behenate | 2,196 | 7 | 3,759,766 | 0% |
| Silver nanocube | 5,038 | 1 | 20,747,564 | 0.104% |

Each control is smaller than one 8,000-frame neighborhood. We measured all its frames separately with its approved detector and verified every resulting frame total. The radial profiles show recorded photons per retained pixel per frame, without fluence or geometry correction. Silver behenate shows peaks in the 264–268 and 300–304 bins. Polystyrene and silver nanocube show predominantly decreasing intensity over the same annulus. Nanocube evidence comes from one run. Each control directory contains its own run-resolved table.

## Shared products and reproduction

The shared result root is `/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/env/assets/results/tsne_2d_emc/cleanup-v2-r40-400/`. The project-relative path starts at `assets/results/tsne_2d_emc/`. The masks, selections and per-radius evidence are in the sibling study `assets/results/bin4_cleanup/v2/`. Its release SHA-256 is `20e0154447d07959faec3a846fa2f2f97348612115f686d3e518b1235b2454d9`.

- `<sample>/selection.parquet` carries run, train, pulse, frame and run-local EMC identity, pump, conditions and cleaned counts. Its sibling `detector.h5` is the fingerprint-checked bin4 detector. Use `clean_photons_40_400` for analysis brightness.
- `<sample>/model_registry/iterNNNN.parquet` contains that generation's new models. Read registries through the selected generation for the cumulative set. Each `<sample>/iterNNNN/` contains `quality.parquet`, `occupancy.csv`, `max_loglikeli.parquet`, `loglikeli/cl.h5` and `matched_classes.parquet`. Match assignment `hit_id` to selection `frame_id`. The HDF5 file carries the model embedding and the coordinates inherited by every assigned frame.
- `generation-comparison.csv`, `representatives.csv`, `matched-averages.pdf` and `overlays.pdf` cover comparisons to `expanded-r40-400/`. G4 `condition_counts.parquet` and `model_summary.csv` retain the underlying numbers. `control-profiles.png` and `<control>/radial_by_run.csv` cover all other approved frames.
- Production used `108f4d8` with EMCClassify locked to `0d6e194cfb005e30edd802c0ca6d8f9093e645ea`. The comparison and viewer used `26f4a49`. All 96 production jobs and four pilots completed. `jobs.jsonl` records submission commands and dependencies. Job 26078493 completed the comparison and stopped in an export-path test whose working directory was already inside assets. Validation-only job 26083747 used `d9d2b0b` to test an actual outside path. Production outputs were reused for this check.
- The execution guide `runtime/tsne_2d_emc/cleanup_v2/README.md` gives the full preparation, pilot and production commands, seed schedule and recovery procedure. `inputs.json` pins the inputs and `artifacts.sha256` records the resulting scientific files. The following commands run from the project checkout with the shared assets and locked uv environment linked.

```bash
source runtime/tsne_2d_emc/env.sh
result=$(realpath assets/results/tsne_2d_emc/cleanup-v2-r40-400)
(cd "$result" && sha256sum --quiet -c artifacts.sha256)
.venv/bin/marimo run runtime/tsne_2d_emc/viewer.py -- --results-root "$result"
```

## Validation record

All 826 frozen input fingerprints passed a second check at delivery. All 11,124 entries in `artifacts.sha256` passed an independent readback. The manifest's SHA-256 is `032064f52b8e1104273111dd6f24de10a5a2a80ea30f63e809ece126a344eb04`. Slurm accounting in `slurm-accounting.psv` covers all 376 production jobs/array elements, four pilot jobs, the original comparison job and its validation-only recovery.

All 20 sample-generation combinations passed checks of full canonical assignment identity, cumulative score monotonicity, accepted registry IDs, occupancy, and every hit's inherited model coordinates. A headless marimo session exercised each generation, loading a selected image and checking a region of interest. For each sample, three measured frames rendered identically through the viewer and masked pattern source. Export tests checked row/ID round trips, refusal to overwrite, empty selections and outside-assets paths. Marimo's static notebook check also passed. Interactive browser gestures remain manually verifiable.

To replay the validation-only recovery on the shared cluster, set `result` as above and submit the same CPU job from its pinned snapshot.

```bash
snapshot="$result/code/d9d2b0be6f926c01c13ac491a8970d95e5de869b"
env -u TMPDIR sbatch --wait --partition=upex --cpus-per-task=4 --mem=48G --time=02:00:00 --job-name=c148-validate --chdir="$snapshot" --output="$result/%x-%j.log" --wrap='bash -ec "source runtime/tsne_2d_emc/env.sh; export MPLBACKEND=Agg; exec .venv/bin/python runtime/tsne_2d_emc/cleanup_v2/validate.py"'
```

**Proposed project-description addition.** CNI-148 provides five verified generations of 2D EMC classifications for bp20, bp30, rods and spheres at `assets/results/tsne_2d_emc/cleanup-v2-r40-400/`, with run-resolved radial profiles for polystyrene, silver behenate and silver nanocube. These products use the frozen CNI-146 sample-union bin1 masks, derived bin4 detectors and retained selections in `assets/results/bin4_cleanup/v2/`. Use the versioned classifications with their own frame selections and detector fingerprints.
