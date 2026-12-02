# bp30 discovery mode review

The CNI-154 follow-up reads the current campaign's nominal, wide and third
fits from `selection/bp30-v1` and the review attachment
`01a23630-f509-7d1b-b516-0fa06844b6f4`. Its publication directory is
`assets/results/pr_assisted_3d/rebuild-v1/selection/bp30-v2/release/`.
The archive contains only third-fit summaries. Replaying the original batches
recovers the fitted quaternions, best states and draws. The replay audit
compares frame identity, size, absolute polar cosine and score to the
archived third fits. A competitive archived solution without a matching
replay makes its azimuth unknown and precludes a core decision.

The screen compares saved peaks and draws within two conditional
log-likelihood units of each frame's best state. It keeps the v1 eligible
pool and revisits competitive size-window crossings and the two most side-on
polar bins. It includes a saved-start bank drawn from the three fit peaks
and high-scoring alternatives with distinct size, sparse cells or geometry.
The three saved-start lanes and the fresh Sobol lane use independent seeds
and two chains each. They use the wide shape bounds, 400 annealed warmup
steps and 1,000 Metropolis steps, with every fifth draw saved. The final
envelope includes the available saved competitive states, all eight new
chain peaks and all new retained draws. The two-unit window is an observed
profile-likelihood sensitivity, with no calibrated posterior coverage
interpretation. Finite independent starts can miss modes.

Each stream retains its own frozen v1 diameter center and annular counts.
A core candidate must pass the size window for every competitive state,
stay within the v1 length, diameter and axis agreement tolerances, and stay
in a single cell when any competitive state lies in the two side-on polar
bins. A targeted core candidate also needs at least two fresh lanes with
competitive peaks and a fresh competitive chain that passes the local
uncertainty criteria. Eligible v1 candidates with no consequential conflict
in their saved fits can qualify using their existing independent banks.
The v1 train, end-on balance and stratified ranking rules are applied to the
resulting core pool. `ambiguity_sensitivity_{a,b}.parquet` contains separate
same-stream candidates with at least one size-eligible competitive state
and unresolved size, geometry, sparse-cell or repeatability evidence.
A matched sensitivity arm can combine the core with a specified subset of
these extra candidates. The sensitivity table exposes the candidates for
that choice, including cases with a size-ineligible best state.

`polar_azimuth_counts.csv` records the size-eligible best-fit count and
the count supported by all or by any of the competitive states in each
cohort and cell. The lower count requires every observed competitive state
of a frame to be eligible and in that cell. The upper count permits at
least one eligible state in that cell and can count one frame in multiple
cells. Polar bins are five equal bins in absolute cosine of the polar
angle, from side-on to end-on. Azimuth bins are six 30° intervals modulo
180°. These are fitted-discovery counts. Stage 3 will evaluate directional
coverage with fresh EMC orientations before expansion.

`seeds_{a,b}.parquet` contains the core identities with unit initial
fluence. The annular proxy divides the measured r40–400 count by the mean
for the same stream and cohort. The separate core-normalized column uses
the same stream's core denominator for a matched sensitivity arm. The
annular proxy also reflects detector support, background and orientation.
The reserved reconstruction tables are copied byte for byte from the
frozen input release. Evaluation enters only the identity audit.

## Rerun

Use the locked project Python from an isolated checkout with shared
`assets` and `.venv` links. Use a fresh campaign directory next to
`bp30-v1` when changing the run bindings.

1. Save the review attachment as `review/cni154-seed-mode-review.csv` under
   the campaign root. Create `logs`, `third/A` and `third/B` there.
2. In separate Slurm GPU arrays per stream, set array range 0–7, source
   `runtime/tsne_2d_emc/env.sh`, load `maxwell cuda/12.3` and run
   `.venv/bin/python runtime/pr_assisted_3d/selection/check_bounds.py "$v1" "$stream" --chunk "$SLURM_ARRAY_TASK_ID" --recover-states "$root/third"`.
   Record the job IDs and output roots in the shared `allocations.tsv`.
3. With the project environment sourced, run
   `.venv/bin/python -m xfel10572.pr3d.selection.mode_review prepare "$root" --stream "$stream"`
   for A and B. These two CPU preparations can run concurrently.
4. Run
   `bash runtime/pr_assisted_3d/selection/submit_mode_jobs.sh "$root" pilot`.
   Inspect the four lane receipts and pilot arrays for finite draws, recovery
   of saved-start scores, appropriate acceptance and matching discovery IDs.
   Then run the same command with `refit`. Both calls record their Slurm
   arrays in `allocations.tsv`. Each array task can be retried with its
   original index.
5. Collect the completed arrays and run
   `.venv/bin/python -m xfel10572.pr3d.selection.mode_review publish "$root"`
   followed by
   `.venv/bin/python runtime/pr_assisted_3d/selection/check_mode_release.py "$root"`.
   The check uses committed code fingerprints, receipt hashes, the frozen
   stage-1 tables, per-cell counts and direct masked photon reads from
   sampled discovery frames.

See `release/release.json`, `release/discovery_decisions.parquet`, the
per-stream plans, third replay audits, and per-lane Slurm receipts for
membership, exclusions and the full lineage.

## bp30-v2 results

| Measure | A | B |
| --- | ---: | ---: |
| Targeted discovery frames | 558 | 537 |
| v1 seeds eligible under all observed competitive modes | 122 / 245 | 118 / 223 |
| v1 seeds eligible under at least one observed competitive mode | 230 / 245 | 209 / 223 |
| Core seeds | 86 | 96 |
| Ambiguity-sensitivity candidates | 462 | 420 |
| Core polar totals, side-on to end-on | 1, 3, 20, 28, 34 | 0, 6, 21, 31, 38 |
| Median core r40–400 photons | 2,467 | 2,336 |
| Median sensitivity r40–400 photons | 810 | 772 |

All 660 third-fit replays matched the archived summaries within the recorded
tolerances. The refits contributed 8,760 independent starts. Stream A's
most side-on core support occupies one azimuth cell and stream B has no
core seed in that polar bin. The core is brighter than v1, whose median
counts were 1,117 and 1,086. The measured sensitivity set and its
per-cell envelope carry the remaining angular uncertainty into review.

Validation verified all 222 v1 and 93 v2 receipts, 88 Slurm-task allocation
records and 64 direct masked-annulus photon checks. The archived and v2
reconstruction partitions match the frozen release byte for byte.
