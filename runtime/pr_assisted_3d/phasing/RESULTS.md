# PR coupling checks on fresh data

Code revision `c422ec1` integrates the phasing operator, CNI-155 engine
`e57c3e5` and CNI-153 input release code `e6cd7fa`. All five final runs are
under `assets/results/pr_assisted_3d/rebuild-v1/phasing/`. Each run records
its inputs, configuration, seeds, environment, source fingerprints, arrays
and output checksums. The CPU runs started independently from fresh state.

## Asymmetric phantom

The 31³ phantom has three different material densities. Both observation
conditions have an unmeasured central ball, a one-sided gap, an outer cutoff
and a known additive background. The table gives ranges over two random PR
seeds. The density score is a cosine after optimizing over translation and
the diffraction twin. The last column compares the predicted intensities
in the missing part of the reciprocal sphere with the noiseless truth.

| Real-space constraint | Clean density cosine | Poisson density cosine | Poisson missing-intensity relative L2 error |
| --- | ---: | ---: | ---: |
| Positive, shrinkwrap, 230 iterations | 0.903–0.997 | 0.915–0.995 | 0.010–0.034 |
| Same prior, 88 iterations | 0.705–0.767 | 0.794–0.845 | 0.064–0.131 |
| Fixed outer support | 0.516–0.587 | 0.596–0.618 | 4.29–4.34 |
| Forced particle inversion | 0.300–0.324 | 0.300–0.313 | 5.93–6.15 |
| Uniform core | 0.264–0.264 | 0.263–0.264 | 11.11–11.14 |

Even with clean data, the loose fixed bound fits measured amplitudes to
roughly 10–12% relative error while missing intensity differs from truth by
a factor of several in relative L2. For this heterogeneous asymmetric target,
a uniform core and real-space inversion introduce large central-power errors.
The default real-density model obeys reciprocal Friedel symmetry throughout.
The variation across seeds and iteration budgets limits precision claims.

## Following the signal into the likelihood

These are matched forks after two EMC updates, with one cold PR call before
the third E-step. The direct and Friedel-pooled rows use different EMC
assumptions. Compare the scores horizontally within each row. The values
are mean marginal training log likelihoods per frame, with the data-only
log-factorial omitted. A second scorer independently interpolated the input
intensity, added detector background, applied exposure and fluence, and
marginalized the 24 orientations. It agreed with the engine in every fork.

| Dataset and EMC convention | EMC-only score | Assisted score | Relative measured signal change | Maximum relative drift of measured shell sums |
| --- | ---: | ---: | ---: | ---: |
| Synthetic, direct | 1482.96 | 1479.30 | 10.1% | 5.62e-9 |
| Synthetic, Friedel-pooled | 1479.45 | 1476.90 | 8.4% | 7.37e-9 |
| bp30, direct | 174.54 | 152.57 | 17.7% | 2.25e-8 |
| bp30, Friedel-pooled | 142.14 | 131.15 | 17.1% | 1.74e-8 |

The synthetic pilot has 64 frames and 67,569 photons, with nonzero fixed
detector background. In its pooled fork, 1,194 voxels have direct exposure,
162 inherit their observed Friedel mate, and 465 receive the density
prediction. All retain their original EMC coverage.

The measured pilot used 16 pump-off frames from 16 run-153 reconstruction-A
trains, 3,576 bin4 detector cells and 8,985 photons. With a fixed zero
background, PR operated on the entire modeled signal. In the pooled fork,
2,672 voxels had positive direct exposure, 1,545 were density-filled and
7,950 retained the incoming EMC estimate. The two measured forks produced
lower next-step training scores. Production and held-out comparisons remain
with CNI-157 and CNI-158. This pilot establishes coupling behavior and does
not estimate resolution or establish a preferred production constraint.

## Reproduction and evidence

The README gives the commands. `asymmetric-final` contains 20 phasing results
and both truth/observation fixtures. `synthetic-direct-final`,
`synthetic-pooled-final`, `bp30-direct-final` and `bp30-pooled-final` each
contain the ordered photon counts, detector factors, masks, pre/post coherent
models, density and independently scored diagnostics. Earlier development
runs in the same backing directory are excluded from this evidence set.
`runtime/pr_assisted_3d/phasing/evidence.sha256` pins the five checksum lists
and the sensitivity figure relative to the phasing output root.

```sh
study_root=assets/results/pr_assisted_3d/rebuild-v1/phasing
manifest="$PWD/runtime/pr_assisted_3d/phasing/evidence.sha256"
(cd "$study_root" && sha256sum -c "$manifest")
for d in "$study_root"/*-final; do
    if test -f "$d/artifacts.sha256"; then
        (cd "$d" && sha256sum -c artifacts.sha256) || exit 1
    fi
done
.venv/bin/python runtime/pr_assisted_3d/phasing/plot_sensitivity.py \
    "$study_root/asymmetric-final" "$study_root/evidence-repeat/constraint-sensitivity.png"
```
