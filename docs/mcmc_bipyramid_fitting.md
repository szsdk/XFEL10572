# Five-fold bipyramid MCMC fitting

## Critical coordinate convention

`mc_spi` evaluates the model against detector reciprocal-space coordinates
normalized as `q / ewald_radius`. Consequently, particle lengths stored in the
model and MCMC result files are **dimensionless model coordinates, not µm**.
For this beamtime the conversion is

```text
model_length = physical_length_nm / (wavelength_nm * ewald_radius)
physical_length_nm = model_length * wavelength_nm * ewald_radius
```

with `wavelength_nm = 0.20664032` and the v3 detector's
`ewald_radius = 8500.0`. Thus the physical
100 nm × 30 nm particle and 6 nm flat tip are initialized as approximately
`0.05693`, `0.01707`, and `0.003416` in the quantities passed directly to
`mc_spi`. The wavelength-radius product is 1756.44272 nm per model unit.

The earlier v2 detector is invalid and must not be used. Its radius was 340 and
its reciprocal coordinates were inconsistent with the corrected geometry.
Job preparation now reads the Ewald radius from the configured detector and
uses that value for model initialization, bounds, and provenance.

The conversion is implemented once in
`spb_pipeline.fitting.models.nm_to_model_length()` and its inverse
`model_length_to_nm()`. Model initialization, perturbation bounds, provenance,
and result viewers use these helpers. Never convert these values with the old
`model_value * 1000` rule.

> **Invalidated earlier fits:** result files generated before this correction
> used 0.100 as the model length under the mistaken assumption that its unit
> was µm. Those fits describe a physical length of only 7.03 nm under the
> correct convention and must not be interpreted as 100 nm results. Regenerate
> the job manifest and rerun the fits before doing parameter analysis.

This stage fits an explicit three-dimensional particle model to the reviewed
CLCC selection. It adapts the `mc-spi`/GeomFT/JobHelper workflow from the
p010482 `kcsa_s2_200ms` runtime while keeping beamtime paths out of the reusable
model and fitting code.

The CUDA implementation is the upstream GeomFT implementation used by the
reference fitting project. Keeping CuPy, Numba, llvmlite, and the Maxwell CUDA
module aligned with that project is required: newer Numba versions and a shell
without the CUDA module caused misleading kernel-compilation failures during
initial bring-up.

## Particle model

`FiveFoldBipyramid` is a convex pentagonal bipyramid with a five-fold rotation
axis and two flat pentagonal truncations. Its Fourier transform is the exact sum
of 30 non-overlapping tetrahedra; there is no voxel resolution parameter.

The initial model and MCMC bounds are:

| Parameter | Initial | Bounds | Proposal σ |
| --- | ---: | ---: | ---: |
| total length | 100 nm | 70–130 nm | 8 nm |
| equatorial diameter | 30 nm | 20–45 nm | 4 nm |
| flat-tip diameter | 6 nm | 1–12 nm | 2 nm |
| orientation | identity | all 3D rotations | global proposals |
| uniform background | `1e-10` | `0–1e-9` | `5e-11` |

The 6 nm tip is deliberately small enough to retain a bipyramidal form while
making the requested flat cap resolvable. The broad length and diameter ranges
cover the supplied 100 nm × 30 nm prior without forcing the fit to it. Tip and
equatorial bounds cannot cross, so every proposed solid remains valid.

The current beamtime does not contain the p010482 per-run
`integrals/rNNNN_proc_sel.h5` background templates. The initial workflow
therefore fits a uniform incoherent background, matching the reference
`kcsa_s3_50ms` no-streak variant. A measured background model can be added in a
later refinement without changing the selected-frame or JobHelper interfaces.

## Selected data and detector

The initial fitting uses exactly the stable frame IDs in:

```text
/gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/clcc_emc2d/
au_bipyramids_30_100_det_v2/selected_hits.parquet
```

It contains 51,633 unique frames from 128 runs. They are read from the bin-4
EMC database and fitted using
`geom/det_260626_v3_bin4.h5`. The generator validates every
selected ID against `emc/db.parquet` before writing jobs.

## Generate and submit

From the repository root:

```bash
source source_this
uv sync

uv run spb-mcmc-prepare au_bipyramids_selected_fivefold \
  --config configs/current.toml \
  --selected-hits /gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/clcc_emc2d/au_bipyramids_30_100_det_v2/selected_hits.parquet \
  --frames-per-job 35000 --num-steps 2000 --samples-per-step 512

manifest=/gpfs/exfel/u/scratch/SPB/202601/p010572/fitting/au_bipyramids_selected_fivefold/jobs.yaml
uv run jh project from-config "$manifest" - run
uv run jh project from-config "$manifest" - run --nodry
```

`source_this` follows the working p010482 environment: on Maxwell it purges
modules, loads `maxwell` and `cuda/12.3`, then activates this repository's own
virtual environment. The local uv project pins CuPy 14.0.1, Numba 0.65.1, and
llvmlite 0.47.0 to the reference versions. It also installs the reference
CUDA 12.6 runtime and NVRTC components used by CuPy; the module-provided CUDA
12.3 toolkit alone is not sufficient for this CuPy build. Do not submit these
GPU jobs from a shell that has not sourced this file. A real-frame smoke test
has passed on both V100 and P100 nodes.

The generator refuses to replace an existing manifest unless `--overwrite` is
explicitly supplied. `selection.yaml` records all model, selection, detector,
and MCMC settings. The selected frames and per-job chunks are also retained.
`--frames-per-job` is an upper target: the generator chooses the required job
count and balances frames evenly among those jobs, avoiding a small final GPU
job. With the current 51,633-frame selection, a 35,000-frame target produces
two chunks of 25,817 and 25,816 frames; two 30,000-frame chunks are impossible
without duplicating data.

### Generalized bent/twisted model

The reusable `ParametricBipyramid` geometry is exposed to `mc_spi` as
`GeneralizedBipyramid`. For the first generalized production fit, topology is
fixed at five parent-polygon edges and four sweep segments per half. A nonzero
corner truncation is maintained throughout MCMC, so all samples share one
cached 10-vertex-per-ring topology and 240 GeomFT tetrahedra.

Continuous fitted parameters and bounds are:

| Parameter | Initial | Bounds | Proposal σ |
| --- | ---: | ---: | ---: |
| length | 100 nm | 70–130 nm | 8 nm |
| middle radius | 15 nm | 10–22.5 nm | 2 nm |
| end radius | 3 nm | 0.5–6 nm | 1 nm |
| bend | 0° | −60–60° | 5° |
| twist | 0° | −90–90° | 7.5° |
| corner truncation | 0.15 | 0.01–0.45 | 0.03 |

The production command is:

```bash
source source_this
export UV_CACHE_DIR=/gpfs/exfel/u/scratch/SPB/202601/p010572/.uv-cache

uv run spb-mcmc-prepare au_bipyramids_selected_generalized_s4 \
  --config configs/current.toml \
  --selected-hits /gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/clcc_emc2d/au_bipyramids_30_100_det_v2/selected_hits.parquet \
  --frames-per-job 35000 --num-steps 2000 --samples-per-step 512 \
  --model generalized --n-edges 5 --segments-per-half 4 \
  --partition upex,allgpu --time 08:00:00

manifest=/gpfs/exfel/u/scratch/SPB/202601/p010572/fitting/au_bipyramids_selected_generalized_s4/jobs.yaml
uv run jh project from-config "$manifest" - run
uv run jh project from-config "$manifest" - run --nodry
```

The generated `selection.yaml` records the topology, detector, coordinate
conversion, sampling settings, partition, and time limit. The 51,633 selected
frames are balanced into chunks of 25,817 and 25,816 frames.

Analyse generalized-model results with:

```bash
# Interactive read-only Marimo application
uv run marimo run apps/generalized_bipyramid_parameter_statistics.py

# Headless analysis and figure/table export
uv run apps/generalized_bipyramid_parameter_statistics.py
```

All fitting applications honor `SPB_PIPELINE_CONFIG`; their default fitting
directory is derived from the configured reconstruction directory rather than
from an embedded proposal path.

### Pump-state and delay analysis

After labeling the VDS metadata with `spb-label-pump` and exporting the
generalized-model parameter statistics, compare fitted parameters on scheduled
pump-on and pump-off pulses with:

```bash
uv run marimo run apps/generalized_bipyramid_pump_probe_statistics.py
```

The notebook uses the `pump_laser_on` value joined by `(run, emc_id)` and reads
typed `delay_ps` and `laser_fluence_mj_cm2` values from
`vds/run_sample_info.parquet`. Because the dataset combines several fluences,
it does not pool all on/off frames into one comparison. It
first calculates the on-minus-off median shift within each run, then compares
those run-level effects by delay and fluence. Blank schemes and delays remain
unknown and are excluded rather than treated as laser-off.

The delay statistic is restricted by default to bright fitted patterns with
`good_photon_count > 4000`, following the reference beamtime convention.
`good_photon_count` is calculated from the bin4 sparse EMC pattern using only
pixels marked `GOOD` by the configured v3 bin4 detector. The threshold is
available in the notebook UI and as `--min-good-photon-count`; selection and
per-condition retention fractions are exported for auditing.

Generate the figures and analysis tables without launching the editor:

```bash
uv run apps/generalized_bipyramid_pump_probe_statistics.py
```

Outputs are written beneath the fitting work directory in
`pump_probe_bright_statistics/`.

The notebook reads the wavelength, Ewald radius, topology, and expected MCMC
sample count from `selection.yaml`. It supports readable in-progress
checkpoints and reports their completion percentage from `score_moment0`, so a
checkpoint is not silently presented as a finished fit. Reload the notebook
after running jobs save a newer checkpoint.

The analysis includes physical dimensions, bend and twist in degrees, corner
truncation, analytic swept volume, score and search-bound diagnostics,
deformation correlations, a correlation matrix, run dependence, and long-axis
orientation. Its default selection rejects the lowest 10% by Poisson score but
does not discard fits exactly on a parameter bound; an optional normalized
bound margin can be applied interactively. Headless outputs are written below
`fitting/au_bipyramids_selected_generalized_s4/parameter_statistics/`.

## Combine and inspect results

After every Slurm job finishes:

```bash
workdir=/gpfs/exfel/u/scratch/SPB/202601/p010572/fitting/au_bipyramids_selected_fivefold
uv run spb-mcmc-combine "$workdir"
uv run apps/bipyramid_mcmc_viewer.py
```

The Marimo app runs as a normal Python program and opens a read-only app server.
It provides an interactive geometry preview, fitted-parameter scatter plot,
per-frame parameter table, and observed-versus-fitted diffraction comparison.
Use `uv run marimo edit apps/bipyramid_mcmc_viewer.py` only when editing the
notebook itself.
