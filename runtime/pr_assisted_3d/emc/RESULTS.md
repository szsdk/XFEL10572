# CNI-155 pilot evidence

The two CPU pilots ran at engine commit `e57c3e5` with CNI-153 input commit
`e6cd7fa` and the locked project Python. Both started from newly seeded
fields. Their exact commands and configuration are in the sibling README and
run records under `assets/results/pr_assisted_3d/rebuild-v1/emc/`.

## Anisotropic synthetic recovery

480 independent Poisson frames trained the model. A separate set of 180
Poisson frames from the same analytic triaxial phantom and discrete
orientation distribution supplied the predictive check. Unequal detector
exposures, known nonzero background and unknown per-training-frame fluences
entered the fit. Scoring marginalizes the orientation and uses the generator's
fluence for each scoring frame. The final model was scored against the cold
start and its own exposure-weighted radial average.

| Statistic | Cold start | Radial average | Final EMC |
| --- | ---: | ---: | ---: |
| Synthetic held-out log likelihood per frame | −630.21 | −380.32 | −316.06 |
| Angular correlation with truth at detector samples | 0.071 | — | 0.709 |

Angular correlation removes the mean in each rounded-radius shell and allows
a global permutation of axes. On the full set of positive-coverage voxels
the final shell-demeaned correlation was 0.345. The interpolation weights
constrain the sampled intensities more tightly than the individual voxel
values. Fluence correlation with truth was 0.842. Exploratory seed checks
showed that the blind fit can settle into different orientation assignments.
The table reports the original configured seed. The finite-group fixture
and its predictive check have limited scope for general SO(3) recovery.

## Measured bp30 ground-state pilot

48 uniformly spaced discovery-A rows spanned 48 runs, with 30,395 photons
across 18,942 good bin4 cells. Exposure summed to 304,270.294 in stored
detector units. Per-frame counts ranged from 273 to 3,214 on the 40–400
annulus. The six iterations refined the quadrature from 16 to 64 rotations.
The incoming-model log likelihood per frame rose from −2,750.60 to −1,683.68
(log-factorial constant omitted). The final fluence range was 0.625–3.886
with mean one, and all intensities were finite and nonnegative. 19,404 voxels
had direct positive exposure, rising to 19,703 after reciprocal Friedel
pooling. The 299 additional voxels carry symmetry-inferred exposure.

These are in-sample numerical diagnostics under the zero-background model.
Iteration count, small sample and coarse quadrature bound the pilot. Physical
shape, resolution and measured held-out predictive performance require the
production and independent validation tracks.

## Verification

The continuous and restarted executions gave identical intensity, fluence,
direct coverage and pooled coverage at steps 20 and 6 respectively. Restart
points were steps 10 and 3. Six focused tests cover an analytic count/exposure
update, fixed background and fluence normalization, permuted detector columns,
one-sided coverage, nested rotations, rejected invalid inputs and stale or
corrupt checkpoints. Both independent CNI-158 EMC checks from `f075296`
also passed, including the previously reported Friedel-only sites. Every
checkpoint and measurement file matched the run manifest, and each
checkpoint referenced its predecessor's SHA-256.

| Run | Final checkpoint | SHA-256 |
| --- | --- | --- |
| `synthetic-v1` | `step-020.h5` | `acef98c12d7180943772f87e71ff67a94c373fec15655c8cddb72cfc16e13fee` |
| `bp30-discovery-a-v1` | `step-006.h5` | `f52e14bb46ed2c1dbb1e79784ec17fda3a2f0e791aa8eae0e585507db9fd65bf` |
