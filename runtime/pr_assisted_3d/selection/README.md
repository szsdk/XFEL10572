# Fresh bp30 seed characterization

CNI-154 used the accepted CNI-153 release at
`assets/results/pr_assisted_3d/rebuild-v1/inputs/`. The delivery is at
`assets/results/pr_assisted_3d/rebuild-v1/selection/bp30-v1/`. The
`release/` child contains the seed tables, disjoint reconstruction inputs,
frame decisions, paired detector links, coverage figure and audit summary.
CNI-153's accepted loader was brought onto this task branch from `e6cd7fa`.

## Load the seeds

Keep each seed cohort and any features, supports or models learned from it
inside its own reconstruction stream. Train membership is frozen by CNI-153.
Reconstruction tables are byte-identical copies of the reserved partitions.

```python
from pathlib import Path
import polars as pl
from xfel10572.pr3d.inputs import InputRelease

run = Path("assets/results/pr_assisted_3d/rebuild-v1/selection/bp30-v1/release")
inputs = InputRelease()
stream = "A"
seeds = pl.read_parquet(run / f"seeds_{stream.lower()}.parquet")
counts, detector, frame_ids = inputs.open("discovery", stream).read(seeds)
reconstruction = pl.read_parquet(run / f"reconstruction_{stream.lower()}.parquet")
```

`initial_fluence` is 1.0 at cold start. `annular_count_factor` is the frame's
good-bin r40–400 count divided by the corresponding stream's seed-mean count.
The proxy has mean one in each stream and is available for an explicit
initialization comparison. It also reflects shape, orientation and missing
detector support. The seed handoff does not carry fitted orientations or
fitted fluence. The parametric fit tables retain these diagnostics separately.

## Methods and decisions

- Quality measures integer photons on the frozen bin4 mask. The r40–220
  signal, r40–240 model, r40–400 worker and r420–600 background annuli are in
  native reciprocal detector coordinates. The diffuse estimate divides the
  outer-annulus photons by its summed exposure, then extrapolates that rate
  into the fit annulus. It is a proxy for a flat diffuse component. The
  detector-corrected second azimuthal moment and radial roughness are
  descriptive. The Friedel proxy matches mutual nearest points at opposing
  projected XY coordinates, then compares the exposure-adjusted counts
  across radial and angular cells. Ewald curvature and coordinate mismatch can
  contribute to this residual along with shot noise and asymmetry.
- Training uses two disjoint seeded subsets of quality-eligible discovery
  frames per stream. The maintained EMCClassify/NeoEMC backend cold-starts
  five 2D intensity classes per shard, runs 36 iterations and scores each
  discovery frame against all surviving classes. Common-line features and
  class t-SNE are regenerated. The assigned classes enter the selection
  strata. Embeddings support review without manual picking. The historical
  studies supplied method ideas and numerical hypotheses. The release receipts
  bind every reused upstream artifact to this rebuild.
- The model is a homogeneous, axially symmetric in shape under the D5h point
  group, straight pentagonal bipyramid with equal flat tips. Tip-to-equator
  diameter ratios are 0.1, 0.2 or 0.3. Diameter is twice the circumradius of
  the pentagon. An affine mapping scales axial length and equatorial diameter
  in nm independently. Reciprocal coordinates are converted to cycles/nm
  using the stored Ewald radius and wavelength 0.20664032 nm. Subvoxel
  quadrature, a padded FFT and trilinear interpolation give a unit-central-
  intensity signal model `I`. Model-relative uniform background `b` varies by
  frame. For measured sites `p`, probabilities are proportional to
  `exposure[p] * (I[p] + b)` conditional on annular count. The saved fitted
  count scale divides the count by the summed rate. The saved profile log
  likelihood omits frame-constant exposure terms.
- A 16,384-point Sobol global search seeds four distinct chains. Annealed
  warmup precedes 400 fixed-proposal Metropolis steps, with draws saved every
  five steps. Fits use broad uniform intervals in size and log background and
  a discrete uniform tip prior. Roll is equivalent under 72° proper rotations
  and the long axis is unoriented. The fit models straight equal tips and
  constant density. A single diffraction pattern can also trade length
  against tilt, especially toward the beam, and differ under search seeds and
  size bounds. A second fresh search and MCMC fits the identical candidate
  list with wider dimensions. The per-chain summaries and credible intervals
  conditioned on the winning chain document local uncertainty and competing
  modes. High between-chain R-hat limits global inference.
- The quality photon range uses a floor of 300 and the 72nd percentile at the
  low end and the 97.5th percentile and cap of 18,000 at the high end. The
  range and the diameter center are computed within each stream.
  `quality_gate.json` records the background and Friedel thresholds. The
  nominal and wide fits must agree within 20° in axis, 22 nm in length and
  4 nm in diameter, and pass the local spread and dimension windows in
  `config.json`. The latter requires both lengths in 72–122 nm and both
  diameters within 5 nm of the stream median among concordant fits. The
  deterministic draw balances five bins in absolute cos(polar angle), six
  bins in projected azimuth, within-polar photon quartiles and observed class.
  It permits two seeds per train and caps the most end-on polar bin at 40%.
  Per-frame flags distinguish quality, refit disagreement, size and sample
  coverage decisions.
- The gap analysis compares each fitted coherent pattern over good and
  excluded cells within the fit annulus. The predicted excluded-signal fraction
  includes detector gaps and the static mask and remains model-dependent.
  Score summaries include photon bands and orientation cells. Raw likelihood
  tracked photon count (Spearman −0.998 in both streams). Even gain over a
  frame-specific radial null tracked polar orientation (−0.70). Selection uses
  measured quality, mode and refit agreement, size and coverage. Absolute fit
  likelihood and likelihood gain are descriptive.

## Results and limitations

| Stage | Stream A | Stream B |
| --- | ---: | ---: |
| Discovery measured and classified | 19,486 | 19,433 |
| Passed quality and fitted under both priors | 3,671 | 3,662 |
| Passed local uncertainty, refit agreement and size | 404 | 440 |
| Orientation-balanced seeds | 245 | 223 |
| Runs with seeds | 103 | 96 |
| Reserved reconstruction | 19,355 | 19,448 |

The five seed polar counts are 17, 19, 35, 76, 98 and 16, 13, 36, 69, 89
in A and B. Selected median fitter diameters are 28.5 and 28.7 nm, and median
annular counts are 1,117 and 1,086. The median predicted excluded coherent
signal is about 22% in each stream, varying with orientation. A tighter
length window reduced the still-unbalanced eligible pools to 303 and 335.
The median selected wide-fit length R-hat was 9.23 and 9.11. The samples
support a coverage-balanced cold-start cohort with repeatable best modes.
The fitted length and orientation distributions remain conditional and
multimodal, and coverage is sparse in side views. The 19,552 held-out
evaluation identities entered only the final partition audit. The 106
confirmed bp30 ASIC exclusions and nine unknown pump states remain visible
in the full audit inventory.

The continuous-solid synthetic check independently integrated six D5h shapes
at the measured detector. All approximate count distributions were within
0.023 total variation of the independent calculation. Five of six fits
jointly met the 12° axis, 12 nm length and 5 nm diameter tolerances. The
sixth had a 21.4 nm length error despite a 0.21 nm diameter error. The GPU
conditional likelihood agreed with the independent CPU evaluation to 0.002
log units. The final acceptance script verified 222 stage receipts against
their committed source and measurement manifest, 64 annular sums from direct
EMC rows, and four prohibited cross-partition loader requests.

## Reproduce or resume

Use the locked project Python from the checkout root and link the worktree's
ignored `assets` and `.venv` to the project backing store and environment.
Each command writes to a versioned campaign directory under shared `assets/`.
The stage receipts bind source, configuration, dependencies, detector
release and upstream outputs. A completed matching chunk is verified and
skipped. A changed binding requires a new campaign directory. Each incomplete
chunk can be retried by its original array index. The shared
`assets/results/pr_assisted_3d/rebuild-v1/allocations.tsv` records the
published Slurm allocations. The historical worktree may need the accepted
CNI-153 input commit before cherry-picking only CNI-154's selection commits.

```bash
source runtime/tsne_2d_emc/env.sh
study=runtime/pr_assisted_3d/selection
root=assets/results/pr_assisted_3d/rebuild-v1/selection/bp30-rerun
mkdir "$root" && chmod u+rwx,g+rx "$root"
mkdir "$root/logs" && chmod u+rwx,g+rx "$root/logs"
gpu='GPUx1&(P100|V100|A100|H200)'
```

Use the following stage order. Submit each stream's same-stage arrays
concurrently where dependencies allow and record each allocated ID in the
shared ledger. The scheduler provides GPU nodes by feature on Maxwell.

| Stage | Streams | Array range | Prerequisite | Resource |
| --- | --- | --- | --- | --- |
| `quality` | A, B | 0–7 | Frozen inputs | CPU |
| `emc --pilot`, `score --pilot` | A | single | Quality then pilot averages | GPU |
| `candidates --pilot` | A | single | Pilot scores | CPU |
| `emc` | A, B | 0–1 | Correctness pilot | GPU |
| `score` | A, B | 0–7 | Stream averages | GPU |
| `candidates` | A, B | single | Stream scores | CPU |
| `fit --pilot` | A | single | Pilot candidates | GPU |
| `fit` | A, B | 0–47 | Fit pilot and stream candidates | GPU |
| `check_bounds.py` | A, B | 0–7 | Stream nominal fits | GPU |
| `check_fit.py` | A | single | Frozen detector | GPU |
| `fit` with `wide.json` | A, B | 0–31 | Stream candidates and bounds pilot | GPU |
| `select` | A, B | single | Both fits within stream | CPU |
| `audit` | A | single | Both frozen seed tables and checks | CPU |

For example, the nominal fit submission for A and the CPU selection commands
are below. Set the stage, stream and Slurm array to the values in the table.
For a pilot pass `--pilot` after the output argument. Use the same command
for a GPU retry, with the original array task index.

```bash
env -u TMPDIR sbatch --parsable -p upex,allgpu -C "$gpu" -c 4 --mem=12G \
  -t 00:25:00 --array=0-47 -J c154-fit-A -o "$root/logs/%x-%A_%a.log" \
  "$study/job.sh" fit A "$root"
.venv/bin/python -m xfel10572.pr3d.selection select A "$root"
.venv/bin/python -m xfel10572.pr3d.selection select B "$root"
.venv/bin/python -m xfel10572.pr3d.selection audit A "$root"
.venv/bin/python "$study/check_release.py" "$root"
```

For the wide fit, create writable `wide/A` and `wide/B` directories under
the campaign. In each, symlink `candidates` to
`../../<stream>/candidates`. Submit the normal fit worker with output
`"$root/wide"`, array `0-31` and `--config "$study/wide.json"`. To run
the focused GPU scripts in their own allocations, load `maxwell cuda/12.3`
in the batch shell after sourcing the project environment. Run
`.venv/bin/python "$study/check_fit.py" "$root"` once and
`.venv/bin/python "$study/check_bounds.py" "$root" "$stream" --chunk "$SLURM_ARRAY_TASK_ID"`
for each bounds task.

Each `A/fit-*` or `B/fit-*` directory and its counterpart under `wide/`
stores `fit.parquet`, a frame-by-chain-by-draw `posterior.npz` and its
receipt. The arrays use xyzw quaternions and a zero-based tip index.
`A/candidates/` and `B/candidates/` contain the 2D class registry, ID-keyed
assignments, CLCC and t-SNE. Each stream's `select/` has the decision table,
score-bias CSV and joint polar, projected azimuth and photon audit.
`release/release.json` provides the full accounting. The audit script can
be run again without writing scientific products.
