# 3D EMC engine and pilot

Use the locked project Python from the checkout root and link the worktree's
ignored `assets` and `.venv` to the project backing store and environment.
Each run creates a new directory in `assets/results/pr_assisted_3d/rebuild-v1/emc/`.
These bounded jobs run on CPU with one BLAS thread.

```sh
source runtime/tsne_2d_emc/env.sh
.venv/bin/python runtime/pr_assisted_3d/emc/test_engine.py
.venv/bin/python runtime/pr_assisted_3d/emc/synthetic.py --run synthetic-v1
.venv/bin/python -m xfel10572.pr3d.emc --run bp30-discovery-a-v1 --frames 48 --background 0
```

The measured command also installs as `xfel10572-pr3d-emc`. It reads evenly
spaced rows from accepted CNI-153 discovery A in release order, before
inspecting any photon values. It retains the full good bin4 annulus at
native 3D coordinate radii 40–400. File offsets, mask and detector factors
come from the maintained CNI-153 adapter. Counts stay integer. The original
flat detector indices and frame IDs are recorded in count-matrix order.
Only discovery A enters this pilot. The synthetic and measured configurations
in this directory specify every iteration. Use a new run name for a rerun.

## Iteration contract

`Measurements(counts, frame_id, pixel_id, q, exposure, background)` takes a
canonical frame-by-pixel CSR matrix and arrays in exactly that order.
`q[p]` is the native curved detector coordinate in xyz order. `exposure[p]`
includes the stored summed bin correction. The background is a fixed diffuse
intensity per detector pixel, in the same units as coherent intensity. The
pilot assumes zero background, so diffuse signal can enter the fitted volume.
No pulse-energy correction or learned background enters this pilot.

For orientation r, the expected photon count is
`f[i] * exposure[p] * (slice[r,p] + background[p])`. The slice is trilinear
interpolation at `R[r] @ q[p] / voxel_size + size//2` in a cubic xyz array.
Every orientation uses the same detector support. The engine raises on
out-of-grid coordinates, empty frames and an unidentified signal scale.
A seeded positive random field and unit fluences initialize the fit.
Friedel pooling constrains reciprocal intensity alone.

The E step computes the dense frame-by-orientation posterior by a log-sum-exp
over equal-weight orientations using the configured inverse temperature.
Reported mean log likelihood uses the incoming model and untempered marginal,
omitting only the frame-wise log-factorial constant. Sobol points pushed to
unit quaternions give deterministic nested SO(3) quadrature as the requested
count increases. This is global grid refinement. The analytic fixture uses
the 24 proper octahedral rotations as an exactly enumerated latent space.

After the configured delay the engine maximizes the expected fluence
likelihood subject to mean fluence one. The multiplier solves
`sum_i K[i]/(expected_rate[i]+lambda) = nframes`. The intensity update allocates
expected signal photons to the contributing voxels in proportion to their
old intensities and interpolation weights, then divides the accumulated
photons by posterior-weighted fluence and exposure. Fixed background takes
its corresponding share of photons. The forward and transpose operators
share weights. Numerical flooring applies only in logarithms and
denominators. Intensity with no exposure retains its incoming value.

`Engine(data, config).initial()` returns a fresh `State`. Calling
`engine.step(state)` returns the next state and the preceding E-step diagnostics.
The M-step numerator and exposure can be Friedel averaged before division.
`direct_coverage` always contains pre-pooling exposure. `coverage` is the
actual denominator used in the fit. Neither includes PR support. At the
phasing boundary, pass the completed state, the config's Friedel flag,
and `state.direct_coverage` to CNI-156's `assist`. It returns a replacement
coherent intensity for the next E step. Use zero reciprocal background for
this adapter because EMC carries the specified detector background separately.
Record coupling configuration, iteration seeds, phasing code and all
stateful PR inputs in the enclosing run's provenance when coupling.

## Checkpoints

A run stores the canonical measurement once in `measurement.h5` (CSR buffers
under `counts/`). Each `step-NNN.h5` stores float64 `intensity`, `coverage`,
`direct_coverage` and frame-ordered `fluence`. Step zero is the cold start.
The UTF-8 JSON `metadata` attribute binds the schema, iteration, input
lineage, ordered data and geometry digests, config, engine source digests,
lockfile SHA-256, runtime versions, parent file digest and state-array digests.
Each array digest hashes the dtype and shape JSON followed by contiguous bytes.
`run.json` records file SHA-256s, command, Git revision, diagnostics and the
verified restart iteration. The pilot reruns from the midpoint and compares
all four output arrays exactly. Files publish by exclusive atomic link.

To resume, recreate the original data and config, compute
`binding = contract(engine, original_provenance, "uv.lock")`, then call
`resume(path, engine, binding, sha256=original_file_digest)`. Supply the
digest from the fresh run record. Continue with `engine.step` from the saved
iteration. Sampling and schedules depend on the absolute iteration and seed.
Include any external coupled-model configuration in the binding and save
any persistent external state separately. The pilot runner persists EMC alone.

The implementation follows the expand–maximize–compress cycle, annealing,
delayed fluence fits, and symmetry pooling in the archived NeoEMC driver
(`02245f2`). It uses an explicit interpolation-aware Poisson update. Memory
includes the sparse observations, dense frame-by-orientation likelihoods,
and a rotation batch of interpolation stencils. The CPU pilot establishes
numerical behavior on bounded inputs.
