# Five-generation gold cohort analysis

The four independent workflows live under `assets/results/tsne_2d_emc/expanded-r40-400/`. All generations use the locked project environment. The original two-generation datasets, report and archives retain their original paths.

The full-data `au_bipyramids_30_100_full_det_v3_bin4_r40_400_p8000_g5_array` README, selection and dependency manifest define the baseline. Its r80–400 counterpart uses the same full sample with a larger beamstop exclusion. The following fractions use integer counts summed over **every indexed hit**, divided by the counts on all original good pixels. Both annuli have positive counts for every hit in each cohort.

| Cohort | Hits | r40–400 | r80–400 |
| --- | ---: | ---: | ---: |
| Au bipyramids 20–70 | 94,060 | 69.94% | 14.68% |
| Au bipyramids 30–100 | 155,973 | 69.37% | 15.18% |
| Au-Pd core-shell nanorods | 432,696 | 60.00% | 17.46% |
| Au spheres | 207,409 | 57.64% | 17.56% |

All four use the reference 40–400 shell to preserve the inner-ring signal. These photon fractions describe signal retention and do not establish an optimum for distinguishing structures. Each extended selection contains the original per-frame run, train/pulse/frame and EMC identities, laser labels and both annulus counts. The source selects good native pixels by the inclusive 3D radius before real-space projection and applies the same selection to photon columns. The resulting models have 163 × 163 pixels. CLCC samples radii 10–79 inside the measured interval, at 70 radii and 100 angles.

The first 32 disjoint shards follow run and EMC row order and differ in size by at most one hit. For the larger bipyramids every shard matches its legacy frame IDs and ordering. The four later generations each use 128 neighborhoods of 8,000 unique hits with jitter sigma 0.5. Neighborhoods can overlap. Fit seeds are 333 + 1,009 × generation + 23 × shard, with no shard term for neighborhood selection. Each shard runs 80 EMC iterations with eight models initially and four later. The reconstruction schedule, Poisson likelihood, fluence normalization and orientation annealing come from the locked EMCClassify/NeoEMC dependencies.

The reserved cumulative ranges end at IDs 255, 767, 1279, 1791 and 2303. Per-shard native models and quality tables record every attempt. Registration requires finite intensity on the measured annulus, no infinity or negative intensity, and the library's original 80% nonzero-disk completeness. Outside-support NaNs become zero only in the scoring copy. Rejected IDs leave gaps. Every selected hit competes against each new registered model at 367 angles, beta 1. Each batch of at most 2,048 frames retains its top two new models. Both prior winners and runners-up participate in the cumulative ranking. `models_evaluated` counts all evaluated models and `retained_candidates` counts the candidates actually merged.

Each verified generation writes `iterNNNN/summary.json` with cumulative attempted, registered and occupied counts, `occupancy.csv` with all registered IDs including zero occupancy, `max_loglikeli.parquet`, and `loglikeli/cl.h5`. Checks include exact full-selection hit IDs at the batch and generation levels, finite scores, non-decreasing cumulative likelihood, usable CLCC features and equality of every pattern coordinate to its winning model's coordinate. Pump, fluence and delay are pooled only within each sample. Differences in brightness and acquisition conditions can affect the maps.

## Submission and recovery

From the checkout root, link the project environment and shared assets as in the parent README. The following commands reproduce the analysis in a fresh output directory. Set `XFEL_EXPANDED_ROOT` to an absolute directory under the shared study results for a separate run. Set the pilot log destination explicitly when overriding the default root.

```bash
source runtime/tsne_2d_emc/env.sh
study=runtime/tsne_2d_emc/expanded
export XFEL_EXPANDED_ROOT="$(realpath -m assets/results/tsne_2d_emc/expanded-r40-400)"
.venv/bin/python "$study/prepare.py"
env -u TMPDIR sbatch --job-name=cni137-r40-pilot --output="$XFEL_EXPANDED_ROOT/%x-%A_%a.log" "$study/job.sh" pilot pilot 0
# Run after the pilot's summary.json exists and sacct confirms success.
.venv/bin/python "$study/submit.py"
```

Pilot job 26067293 completed on one H200. Its first bp30 shard contained 4,875 training hits. All eight models passed registration and all eight won scores among 1,024 held-out hits. Checks included direct masked raw-frame comparisons and the model-to-pattern embedding lookup. Its `pilot.pdf` is a validation figure.

Production uses code snapshot `17ea88d` under the shared output root. Each cohort follows fit → register → score → embed, with neighborhood generation before each subsequent fit. Fit and score each use eight strided array elements with a two-element concurrency limit per cohort. Each element requests one H200 node, 4 CPU cores, 48 GiB and six hours. Dependencies require predecessor success. The 96 submitted jobs, commands, dependencies, and immutable working directory are in `jobs.jsonl`. Log names include job name, array job ID and element. The submission utility reuses journaled IDs after interrupted submission.

```bash
ids=$(jq -rs 'map(.job) | join(",")' "$study/jobs.jsonl")
sacct -X -j "$ids" -P -o JobID,JobName,State,ExitCode,Elapsed
squeue -j "$ids" -o '%i %T %M %R'
```

On a failed array element, inspect its exact log and `sacct` exit code. For a transient failure the individual element can be requeued with `scontrol requeue ARRAYJOBID_ELEMENT` where Slurm permits it. If dependent stages have been cancelled, use their recorded sbatch commands with the restored predecessor's job ID, in original order, and record each replacement ID. Export the same absolute `XFEL_EXPANDED_ROOT` and unset `TMPDIR` when replaying commands. Each fit writes the same deterministic shard outputs on retry.

## Inspection

```bash
.venv/bin/marimo run runtime/tsne_2d_emc/viewer.py -- --workflow-root "$XFEL_EXPANDED_ROOT/bp30"
MPLBACKEND=Agg .venv/bin/python "$study/compare.py" --generation 4
```

The viewer loads IDs and coordinates for all registered models, then reads the selected image on demand. A measured frame preview uses the same annulus as the chosen workflow. The comparison command requires a verified summary for every cohort at the selected generation. It writes a PDF with the four most occupied models per cohort, a cross-cohort CSV, per-model coordinates and brightness/occupancy summaries, and frame counts by run, pump, fluence, delay and model. The `--pilot` flag exercises the same report and image readers on held-out pilot hits.

## Completed expanded runs

All 96 manifest jobs completed successfully. The final registries contain all 2,304 attempted averages per cohort. Winning models number 2,240 for the 20–70 bipyramids, 2,292 for the 30–100 bipyramids, 2,303 for the core-shell nanorods and 2,301 for the spheres. The largest class accounts for 0.59%, 0.43%, 0.35% and 0.41% of the respective cohorts. Each map was fitted separately. Its axes have no shared orientation across samples.

After running the generation 4 comparison above, run the following in the same project environment to verify the viewer inputs and package the results.

```bash
MPLBACKEND=Agg .venv/bin/python runtime/tsne_2d_emc/expanded/package_results.py
```

The delivery includes a reconstruction registry, full-hit assignments, model and pattern embeddings, quality metrics and occupancy for each of the five generations. The frame metadata in each cohort's `selection.parquet` joins to any generation by matching `frame_id` to `hit_id`. The final `condition_counts.parquet` gives counts by run, pump state, fluence, delay and model. Extract files together, preserving their directory structure, and point the viewer's `--workflow-root` to the extracted cohort directory.
