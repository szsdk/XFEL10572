# Phase retrieval and EMC coupling

The CPU operator uses an odd Cartesian cube with the origin at index
`(n//2, n//2, n//2)` in both spaces. Its FFT convention has an unscaled
forward transform. Each call starts a new random real density. There is no
checkpoint, template input or support cache. Assign independent seeds and
training data to each reconstruction stream. Never fit a support to held-out
photons. SciPy supplies the FFT and spatial filters.

## Physical assumptions and controls

The prior is a real density in a centered spherical *outer bound*. Set its
radius in real-space voxels using the reciprocal grid spacing and a declared
physical size bound for the study. The synthetic and pilot radii are numerical
test settings. Positivity is optional. The default admits heterogeneous
density and arbitrary particle asymmetry. Optional D5 and D5h average rotations
about axis 2, including twofold rotations about axis 0. D5h adds the equatorial
mirror. Grid interpolation makes fivefold symmetry approximate. The explicit
inversion option is a separate centrosymmetric particle hypothesis.

`phase(intensity, coverage, background=..., constraints=..., coupling=...,
seed=..., fill_domain=...)` subtracts a supplied reciprocal-space background
in intensity units, clips negative residuals and reports their count.
A real density requires Hermitian Fourier amplitudes. The modulus projection
therefore pools the intensities of Friedel mates by exposure, and constrains
both amplitudes when either is observed. A measured zero is an amplitude
constraint. Sites with neither mate observed, including a central beamstop,
are free. Under this model the DC can be poorly identified.

The RAAR iteration uses measured moduli followed by support/positivity
projection of the reflected density, then finishes with error reduction.
`shrink_every=0` keeps the spherical bound fixed. Otherwise a threshold of
the Gaussian-smoothed absolute density updates support inside that bound.
`uniform_fraction` pulls the one-voxel-eroded core toward its current mean
(zero disables it). Tight bounds, an enforced point group and homogenization
are physical priors that can bias a heterogeneous or misaligned particle.
Configure the radius, update cadence, threshold, beta and iteration counts
explicitly for production. A run can stagnate or change the inferred beamstop
power substantially while still fitting the measured moduli.

## Coupling contract

After `engine.step(state)`, call `assist(new, constraints=..., coupling=...,
seed=..., fill_domain=..., friedel_pooled=engine.config.friedel)` and pass its
first return value to the next `engine.step`. The start and interval count
completed EMC steps from one. Use the same rule after restart, deriving the
PR seed from stream and completed iteration. Off-schedule calls return the
original state and `None`. The CNI-155 signal is already coherent. Detector
background stays in its native pixel order and enters the next Poisson mean
once through the engine, scaled by pixel exposure and frame fluence.

The raw density prediction is `projected = |FFT(density)|²`. On sites with
positive direct exposure, PR rescales its prediction to the unweighted sum
of EMC coherent intensities in each rounded-radius shell. A constant
`strength` blends the two within that shell. If predicted shell power vanishes
the measured reference is kept. On requested unobserved sites PR uses its raw
prediction and marks `prior_filled`. Other unobserved sites have zero in the
operator output and keep their incoming model value in the adapter. Coverage
and fluence always come from EMC. `PhaseResult.measured` identifies direct
coverage. Unfilled sites are the complement of measured and prior-filled.
The raw density intensity and the blended next signal are distinct products.

For an EMC run with Friedel pooling, also pass `direct_coverage` from before
EMC pools exposure. A missing mate inherits its observed partner's blended
signal in the next likelihood. This operation never adds detector coverage.
Use a symmetric inpainting domain and record direct coverage alongside any
pooled EMC exposure in artifacts. A run with `friedel=False` already exposes
direct coverage in its state. The independent modulus constraint still uses
Friedel mates in that case.

## Checks

From the repository root with the project uv environment and shared assets
mounted, run the following. Omit `--run NAME` for an in-memory check, or
choose a new name to retain arrays, diagnostics and checksums. Existing runs
are refused.

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python runtime/pr_assisted_3d/phasing/check_synthetic.py --run asymmetric-v1
```

The phantom has three different material densities and lacks particle
inversion symmetry. Its truth is used only to generate and score test data.
The test crosses two PR seeds with clean and Poisson-noisy data, missing DC,
one-sided detector gaps, short and long schedules, fixed support, inversion
and a uniform-core constraint. Density cosine allows translations and the
diffraction twin. Missing-intensity error is relative L2 over unobserved
in-domain sites, including DC. Amplitude error uses directly measured sites
and the raw projection before shell matching.
