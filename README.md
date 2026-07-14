# SPB data pipeline

Reusable Python tooling for SPB experiment data processing at European XFEL.
The repository is organized as a complete analysis pipeline; VDS production is
the first implemented stage, not the boundary of the project.

## Pipeline layout

```text
src/spb_pipeline/
├── config.py          experiment-independent configuration loader
├── vds/               CXI/VDS generation, validation, and Slurm jobs
├── preprocessing/     calibration, masking, filtering, hit selection
├── visualization/     reusable plotting and viewer support
├── reconstruction/    EMC and other reconstruction workflows
├── fitting/           model fitting and parameter estimation
└── analysis/          downstream scientific analysis
apps/                   directly executable Marimo applications
configs/                experiment-specific paths and scheduler settings
jobs/                   generated JobHelper manifests
```

The empty stage packages establish stable import locations for future modules,
so adding later processing stages will not require reorganizing VDS code.

## Environment

```bash
export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync
```

Both `.venv` and `.uv-cache` remain in the project scratch directory.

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

[slurm]
partition = "upex"
max_parallel = 20
time = "01:00:00"
memory = "4G"
```

Commands default to `configs/current.toml`; pass `--config` to select another
experiment. For a future beamtime, create a new configuration file instead of
editing package code.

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

The generator uses `extra-data-make-virtual-cxi` and adds the virtual
`entry_1/instrument_1/litpixels` dataset. Existing files are inspected and
skipped; replacement requires `--force`.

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
litpixel, hit/EMC, and optional four-module event metadata. If an experiment
has no event files, the two event columns are null.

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

For proposal p010572, processed files were verified as AGIPD1M data containing
corrected images and `litpx/litPixels`. The configured detector contains
1,048,576 pixels, matching the `16 × 512 × 128` layout.
