# SPB data pipeline

Reusable Python tooling for SPB experiment data processing at European XFEL.
The repository is organized as a complete analysis pipeline; VDS production is
the first implemented stage, not the boundary of the project.

## Pipeline layout

```text
src/spb_pipeline/
├── config.py          experiment-independent configuration loader
├── db/                typed run/sample, frame, and sparse EMC data access
├── vds/               CXI/VDS generation, validation, and Slurm jobs
├── preprocessing/     calibration, masking, filtering, hit selection
├── visualization/     reusable plotting and viewer support
├── reconstruction/    EMC and other reconstruction workflows
├── clcc_emc2d/        iterative 2D EMC/CLCC workers and Slurm orchestration
├── fitting/           model fitting and parameter estimation
└── analysis/          downstream scientific analysis
apps/                   directly executable Marimo applications
configs/                experiment-specific paths and scheduler settings
jobs/                   generated JobHelper manifests
```

The empty stage packages establish stable import locations for future modules,
so adding later processing stages will not require reorganizing VDS code.
The reviewed package boundaries, implementation conventions, and deferred
technical debt are recorded in
[`docs/architecture.md`](docs/architecture.md).
The three centralized data stores, their schemas, build order, and Python APIs
are documented in [`docs/database.md`](docs/database.md).

## Environment

```bash
export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync
```

Both `.venv` and `.uv-cache` remain in the project scratch directory.
For CUDA fitting and reconstruction jobs, run `source source_this` first; it
loads the same Maxwell CUDA 12.3 module stack as the reference fitting project.

## Experiment configuration

Reusable code contains no proposal-specific paths. Each experiment has a TOML
configuration such as [configs/p010572.toml](configs/p010572.toml):

```toml
[experiment]
proposal_dir = "/gpfs/exfel/exp/SPB/202601/p010572"
vds_dir = "/gpfs/exfel/u/scratch/SPB/202601/p010572/vds"
detector_file = "/path/to/detector.h5"
events_dir = "/path/to/optional/events"
metadata_dir = "/path/to/vds-metadata"
emc_dir = "/path/to/emc"
run_info_file = "/path/to/exported/run_info.csv"
run_database_file = "/path/to/vds/run_sample_info.parquet"
adu_per_photon = 1.0
event_modules = [3, 4, 8, 15]
event_litpixel_threshold = 2.5
event_inner_asics = true

[slurm]
partition = "upex"
max_parallel = 20
time = "01:00:00"
memory = "4G"
```

Commands default to `configs/current.toml`; pass `--config` to select another
experiment. For a future beamtime, create a new configuration file instead of
editing package code.

### Run/sample database

The spreadsheet CSV is an import source, not a runtime API. Build the typed,
normalized Parquet database once after updating the run log:

```bash
uv run spb-run-db --config configs/p010572.toml
```

This writes `vds/run_sample_info.parquet` atomically. A second identical run is
an idempotent no-op; use `--force` only when the source has genuinely changed.
VDS labeling, sample selection, reconstruction, and pump–probe analysis all
read this table through `spb_pipeline.db` with Polars. The p010572 database has
447 unique runs and 18 typed columns. Future beamtime configurations may omit
`run_database_file`; it then defaults to `vds_dir/run_sample_info.parquet`.
See [`docs/database.md`](docs/database.md) for the normalized schema, safe
replacement behavior, query examples, and the distinct per-frame and EMC
indexes managed by the same package.

### X-ray beam parameters for p010572

The beamtime used an X-ray photon energy of **6.0 keV**, corresponding to a
wavelength of **0.20664032 nm** (**2.0664032 Å**). This value comes from the
facility XGM control dataset
`SPB_XTD9_XGM/XGM/DOOCS/pulseEnergy.wavelengthUsed.value`; the same value is
recorded upstream at
`SA1_XTD2_XGM/XGM/DOOCS/pulseEnergy.wavelengthUsed.value`. The dataset unit is
`nm`, and the conversion is `E[eV] = 1239.841984 / wavelength[nm]`.

Representative runs 151, 155, 190, 203, 282, and 412 all record the same
wavelength. Run 160 does not contain these XGM control sources, so its value is
inferred from the surrounding runs. The `Laser Wavelength` column in
`run_info.csv` refers to the optical pump laser and must not be interpreted as
the X-ray wavelength.

## Stage 1: VDS production

List or build calibrated runs:

```bash
uv run spb-vds --config configs/p010572.toml --list
uv run spb-vds --config configs/p010572.toml 151 152
```

Validate a VDS, including reading its first detector frame:

```bash
uv run spb-vds-validate --config configs/p010572.toml \
  /gpfs/exfel/u/scratch/SPB/202601/p010572/vds/proc/r0151_proc.cxi
```

The generator uses `extra-data-make-virtual-cxi`, adds the virtual
`entry_1/instrument_1/litpixels` dataset, and aligns the processed REDU
`hitFlag` into `entry_1/instrument_1/is_hit`. A replacement is built and
enriched as a temporary CXI before it atomically replaces the previous file.
Existing files are inspected and skipped unless `--force` is supplied.

### Processed-data online hit flag

The processed AGIPD data also contain the online REDU hit-finder decision at
`INSTRUMENT/SPB_DET_AGIPD1M-1/REDU/SPI_HITFINDER:output/data/hitFlag` in
`proc/rNNNN/CORR-RNNNN-REDU00-SNNNNN.h5`. It is a per-frame `uint8` flag.
VDS generation requires every VDS `(trainId, pulseId)` to match exactly one
REDU frame and preserves the aligned flag as `entry_1/instrument_1/is_hit`.
Extra REDU frames are allowed when detector completeness caused the VDS to
omit a train.

`is_hit` is the authoritative hit selection for refinement. Metadata assigns
an `emc_id` to each true flag in VDS order, and `save_hits` exports exactly the
same frames in the same order. The legacy mutable `hit_indices` dataset is no
longer generated. For example, run 155 has 190 `is_hit` frames out of 704,765
processed frames, 190 non-null metadata `emc_id` values, and 190 patterns in
each full-resolution and bin4 EMC file.

### Pump-laser pulse assignment

The run-level `pump_laser_scheme` in `run_sample_info.parquet` is expanded into
a pulse-level repeating pattern. AGIPD X-ray pulse IDs advance by four, and
the first element of every scheme corresponds to pulse ID zero:

```python
pulse_ordinal = pulse_id // 4
pump_laser_on = scheme.split("/")[pulse_ordinal % pattern_length] == "ON"
```

| Run-log value | Scheduled state |
|---|---|
| `ON/ON/ON` | every pulse on |
| `ON/OFF` | `pulse_id % 8 == 0` |
| `ON/OFF/OFF` | `pulse_id % 12 == 0` |
| `OFF`, `No laser` | every pulse off |
| blank | unknown (never silently interpreted as off) |

The pattern restarts independently in every train; `trainId` does not change
the phase. Because generated VDS files omit pulse zero and begin at pulse ID 4,
their visible `ON/OFF/OFF` sequence begins `OFF, OFF, ON`.

This phase was checked using the raw digitizer sources
`SPB_LAS_SYS/ADC/UTC1-1:channel_0.output` (X-ray reference) and
`SPB_LAS_SYS/ADC/UTC1-1:channel_1.output` (800 nm photodiode). Their peaks are
separated by 96 and 288 digitizer samples, respectively, and the first pump
peak coincides with X-ray pulse zero. The result is consistent across runs 25,
26, 155, and 190. Additional checks found a laser spacing of 96 digitizer
samples for run 34 (`ON/ON/ON`), 192 for runs 259 and 378 (`ON/OFF`), and 288
for run 387 (`ON/OFF/OFF`), against an X-ray spacing of 96 samples. In every
case the active pattern begins at X-ray pulse ordinal zero (run 34 has a
constant 11-sample channel offset but the same cadence).

The formula represents the **scheduled** pump state, not proof that the laser
reached the sample. The upstream photodiode timing train is also present in
run 24, which is recorded as `No laser`. Run 313 is explicitly `OFF`, although
its upstream waveform also shows the timing pulse train. Always gate the pulse
formula using the run-level scheme.

VDS CXI files store `entry_1/instrument_1/pump_laser_on` as `int8`: `1` is
scheduled on, `0` is scheduled off, and `-1` is unknown. The dataset records
the normalized scheme and phase convention in HDF5 attributes. Corresponding
metadata Parquet files contain nullable Boolean `pump_laser_on` and string
`pump_laser_scheme` columns. Label existing products reproducibly with:

```bash
uv run spb-label-pump --config configs/p010572.toml
```

The command verifies existing labels before writing, atomically replaces each
Parquet file, and writes `vds/pump_laser_label_audit.csv`. Use `--replace` only
to deliberately replace labels whose stored content differs from the run log.

The complete waveform analysis, selectable-run plots, peak alignment, and
interpretation are in
[`analysis/pump_laser_timing/pump_laser_timing.py`](analysis/pump_laser_timing/pump_laser_timing.py).

## JobHelper and Slurm

Generate a manifest for every run containing enough AGIPD modules:

```bash
uv run spb-vds-jobs --config configs/p010572.toml
```

Override scheduler settings when necessary:

```bash
uv run spb-vds-jobs --config configs/p010572.toml \
  --max-parallel 10 --partition upex
```

Preview and submit with JobHelper:

```bash
uv run jh project from-config jobs/vds_proc.yaml - run
uv run jh project from-config jobs/vds_proc.yaml - run --nodry
```

The manifest stores the selected configuration path in every task. JobHelper
records scripts and outputs under `log/slurm`, commands under `log/cmd.log`, and
project state under `log/project`. Regenerating the manifest preserves its
previous version as `jobs/vds_proc.yaml.previous` when content changes.

## Stage 2: VDS metadata

The refactored beamtime-10482 metadata builder creates one compressed Parquet
table per CXI. It preserves train, pulse, frame, pulse-energy, 16-module
litpixel, `is_hit`, hit/EMC, and optional four-module event metadata. `emc_id`
is derived directly from `is_hit`, so metadata can be generated before the
EMC files without depending on mutable VDS state. If an experiment has no
event files, the two event columns are null.

Build selected runs locally, or generate and submit the JobHelper array:

```bash
uv run spb-vds-meta --config configs/p010572.toml --runs 47
uv run spb-vds-meta-jobs --config configs/p010572.toml
uv run jh project from-config jobs/vds_metadata.yaml - run
uv run jh project from-config jobs/vds_metadata.yaml - run --nodry
```

Outputs use names such as `vds/r0047_proc.parquet`. Existing outputs are
skipped; pass `--force` only when replacement is intentional. Each write is
completed as a temporary file and atomically renamed.

## Stage 3: REDU hit export

The optional compact event file remains available for diagnostic analysis. It
is not used to decide which frames are exported as hits.

```bash
uv run spb-events --config configs/p010572.toml 47
```

Export all frames for which the VDS REDU `is_hit` flag is true to
full-resolution and 4-by-4-binned sparse EMC files:

```bash
uv run spb-save-hits --config configs/p010572.toml 47
```

The port uses `emcfile` and does not require Dragonfly. Processed data is
already photonized, so p010572 configures `adu_per_photon = 1.0`. Outputs are
written atomically to `emc/rNNNN.emc` and `emc/bin4/rNNNN.emc`; existing files
require `--force`. `save_hits` treats the VDS as immutable and does not write
selection datasets back into it.

EMC conversion uses chunk-parallel VDS readers rather than assigning one
process per detector module. `experiment.save_hits_workers` controls the
reader count (8 for p010572), and each worker photonizes an ordered slice of
the hit list into sparse temporary EMC chunks under `emc/.save_hits_tmp`.
Those chunks are streamed into the final full-resolution and bin4 files in
the original hit order, then atomically installed. The worker count is capped
at `SLURM_CPUS_PER_TASK`; use `spb-save-hits -j N` to override it locally.

Build metadata and EMC output for one existing VDS with the compatibility
command below. EMC outputs are never silently replaced:

```bash
uv run spb-through-hits --config configs/p010572.toml 47
```

Generate and submit standalone JobHelper tasks for selected runs:

```bash
uv run spb-through-hits-jobs --config configs/p010572.toml --runs 47 48 --force
uv run jh project from-config jobs/through_hits.yaml - run
uv run jh project from-config jobs/through_hits.yaml - run --nodry
```

## Refinement workflow

Regenerate VDS, metadata, and EMC files for every full-detector processed run
with REDU output using one dependent JobHelper project:

```bash
export UV_CACHE_DIR=/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/.uv-cache
uv run spb-refinement-jobs --config configs/current.toml --force
uv run jh project from-config jobs/refinement_pipeline.yaml - run
uv run jh project from-config jobs/refinement_pipeline.yaml - run --nodry
```

The manifest contains three run-aligned arrays connected by whole-stage
`afterok` dependencies: VDS generation, metadata generation, then `save_hits`.
If any task in a stage fails, Slurm does not start the downstream stage.
`slurm.max_parallel = 0` produces arrays without a `%N` concurrency cap; use a
positive value in the experiment configuration when filesystem load should be
limited.

After independently validating or repairing an earlier stage, resume without
repeating it using `--start-at metadata` or `--start-at save-hits`.

## NeoEMC 2D reconstruction

The CUDA reconstruction stage follows NeoEMC's
`cuda_multiple_2d_model.py` example and uses the `merging` branch installed
by `uv` over SSH. It consumes bin4 EMC files, generates a matching binned
detector under `reconstruction/geometry`, and defaults to 16 classes and 5
iterations. Per-class mixture weights are balanced during the initial
classification so that random initialization cannot irreversibly empty 15 of
the 16 models. Five iterations are used for this exploratory result because
the current data develops non-finite likelihoods in longer, strongly forced
16-class runs; the writer rejects non-finite checkpoints. Generate and submit
the initial run 16/19/47 reconstruction with:

```bash
uv run spb-neoemc-2d-jobs 16 19 47 --classes 16 --iterations 5
uv run jh project from-config jobs/neoemc_2d.yaml - run
uv run jh project from-config jobs/neoemc_2d.yaml - run --nodry
```

Results are stored in
`reconstruction/neoemc_2d/r0016_r0019_r0047/reconstruction.h5`; the job also
writes `classes.png`. Regenerate the gallery without a GPU using:

```bash
uv run spb-neoemc-2d-plot \
  /gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/neoemc_2d/r0016_r0019_r0047/reconstruction.h5
```

For a sample-wide reconstruction, select input runs reproducibly from the
beamtime run log instead of maintaining a hand-written run list. The selector
skips missing and zero-pattern bin4 EMC files. The following slow annealing
schedule starts at beta 0.10 and multiplies it by 1.10 every eight iterations
(beta 0.236 at iteration 80):

```bash
uv run spb-neoemc-2d-jobs --sample 'Au bipyramids 30-100' \
  --classes 32 --iterations 80 \
  --beta-start 0.10 --beta-multiplier 1.10 --beta-interval 8 \
  --output jobs/neoemc_2d_au_bipyramids_30_100.yaml
uv run jh project from-config jobs/neoemc_2d_au_bipyramids_30_100.yaml - run --nodry
```

`--result-label` can override the automatic output-directory name. The job
writes checkpoints every five iterations, including the current beta value,
to `reconstruction/neoemc_2d/<label>/reconstruction.h5`.

The detector-mask investigation and its executed, reviewable figures are in
`analysis/detector_mask_review/detector_mask_builder.ipynb`. The current
p010572 configuration uses the corrected `geom/det_260626_v3.h5`; its bin4
counterpart is `geom/det_260626_v3_bin4.h5`. The v2 geometry is invalid and
must not be used for new visualization, reconstruction, or fitting.

The iterative multi-model EMC, likelihood, CLCC, t-SNE, and neighbourhood
resampling workflow is documented in
[`docs/clcc_reconstruction.md`](docs/clcc_reconstruction.md).

The five-fold, flat-tip bipyramid model and selected-frame MCMC workflow are
documented in
[`docs/mcmc_bipyramid_fitting.md`](docs/mcmc_bipyramid_fitting.md).
That document also records the critical `mc_spi` length convention: model
coordinates are dimensionless because detector reciprocal-space coordinates
are `q / ewald_radius`. For p010572, convert with
`model_length = physical_length_nm / (0.20664032 * 8500.0)`; model values are
not lengths in µm. Fits made with the former µm assumption are invalid and
must be regenerated.

## Visualization application

Run the Marimo application directly, without the editor:

```bash
SPB_PIPELINE_CONFIG=configs/p010572.toml \
  uv run apps/vds_diffraction_viewer.py
```

Launch it as a web application or open it for editing:

```bash
SPB_PIPELINE_CONFIG=configs/p010572.toml \
  uv run marimo run apps/vds_diffraction_viewer.py
uv run marimo edit apps/vds_diffraction_viewer.py
```

Browse generated EMC hit files with the corresponding metadata and detector
geometry:

```bash
SPB_PIPELINE_CONFIG=configs/p010572.toml \
  uv run apps/emc_diffraction_viewer.py
SPB_PIPELINE_CONFIG=configs/p010572.toml \
  uv run marimo run apps/emc_diffraction_viewer.py
```

For proposal p010572, processed files were verified as AGIPD1M data containing
corrected images and `litpx/litPixels`. The configured detector contains
1,048,576 pixels, matching the `16 × 512 × 128` layout.
