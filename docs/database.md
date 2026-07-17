# Centralized data access

`spb_pipeline.db` is the supported entry point for run-level metadata,
per-frame metadata, and sparse EMC patterns. These stores have different
lifecycles and should not be conflated:

| Store | Default location | Identity | Purpose |
|---|---|---|---|
| Run/sample database | `vds/run_sample_info.parquet` | `run` | Typed run log, sample labels, and pump conditions |
| Frame metadata | `vds/rNNNN_proc.parquet` | `frame_id` | Per-pulse detector metadata and the run-local `emc_id` |
| EMC index | `emc/db.parquet` | `frame_id` or `(run, emc_id)` | Maps selected frames to sparse EMC patterns |

All proposal-specific locations come from `PipelineConfig`. New code should
import these interfaces from `spb_pipeline.db`, not parse `run_info.csv`, glob
frame tables itself, or import the historical reconstruction database module.

## Run/sample database

The beamtime spreadsheet export is an input artifact. Convert it once to the
normalized Parquet table configured by `experiment.run_database_file`:

```bash
export UV_CACHE_DIR=/gpfs/exfel/u/scratch/SPB/202601/p010572/.uv-cache
uv run spb-run-db --config configs/p010572.toml
```

The importer locates the `Run No.` header even when the CSV has introductory
rows, validates all 18 expected columns and their units, and produces one
sorted row per unique run. Empty cells remain null. Numeric fields are stored
as numeric Polars types, while pump schemes are uppercased and normalized to
values such as `ON/OFF/OFF` or `NO LASER`.

The write is atomic. Rebuilding from unchanged input is a no-op. If the source
has changed, the existing database is retained unless replacement is explicitly
authorized:

```bash
uv run spb-run-db --config configs/p010572.toml --force
```

For a future beamtime, set `run_info_file` to its exported CSV and optionally
set `run_database_file`. If the latter is omitted, it defaults to
`vds_dir/run_sample_info.parquet`. The CLI also accepts `--source` and
`--output` for a deliberate one-off import.

The normalized columns are:

```text
run, run_type, sample, repetition_rate_mhz, num_pulses, transmission,
hit_rate, pump_laser_scheme, laser_fluence_mj_cm2, delay_ps,
laser_wavelength_nm, laser_pulse_width_fs, laser_beam_size, he_flow_rate,
co2_flow_mln_min, n2_flow_ls_min, dp_psi, comments
```

Use the validated API rather than calling `polars.read_csv` in feature code:

```python
from spb_pipeline.db import load_run_info, runs_for_sample

runs = load_run_info(config.run_database_path)
sample_runs = runs_for_sample(config.run_database_path, "Au bipyramids 30-100")
```

`runs_for_sample` deliberately uses an exact sample-label match. This prevents
similarly named preparations from being combined silently.

## Per-frame metadata

Use `scan_frame_metadata` when an analysis needs pulse-level tables. It returns
a Polars `LazyFrame`, allowing selection and filtering to be pushed into the
Parquet scan:

```python
import polars as pl
from spb_pipeline.db import scan_frame_metadata

hits = (
    scan_frame_metadata(config.metadata_dir, runs=[155, 156])
    .filter(pl.col("emc_id").is_not_null())
    .select("run", "train_id", "pulse_id", "frame_id", "emc_id")
    .collect()
)
```

Passing no run list scans all `r????_proc.parquet` files. Explicitly selected
runs are checked for missing files. The stable cross-run identity is
`frame_id = (train_id << 12) | pulse_id`; `emc_id` is local to a run and is
contiguous in exported hit order.

## Sparse EMC database

After metadata and both full-resolution and bin4 EMC files exist, build the
global index:

```bash
uv run spb-emc-db --config configs/p010572.toml
```

The builder verifies that every run has contiguous `emc_id` values and that
both EMC resolutions contain the expected pattern and pixel counts before it
atomically writes `emc/db.parquet`.

Open the index and lazy random-access pattern collections through an explicit
configuration:

```python
import polars as pl
from spb_pipeline.db import open_databases

index, bin1, bin4 = open_databases(config)
selection = index.filter(pl.col("run") == 155).head(10)
patterns = bin4.query(selection)
```

Selections may contain `frame_id`, or both `run` and `emc_id`. Their row order
is preserved. EMC files are not opened until patterns are requested, so
viewers and fitting tools can select frames without loading every diffraction
pattern into memory.

`spb_pipeline.reconstruction.database` remains a lazy compatibility shim for
old serialized JobHelper payloads and imported scripts. New code must use
`spb_pipeline.db`; the shim can be removed after historical manifests no
longer need to deserialize it.

## Update order and validation

When the run log or hit products change, update dependent products in this
order:

1. Rebuild `run_sample_info.parquet` from the reviewed CSV export.
2. Generate or relabel VDS files and per-run frame metadata.
3. Regenerate sparse EMC files when the selected hits changed.
4. Rebuild `emc/db.parquet` before reconstruction, visualization, or fitting.

The run/sample database is a small tracked-by-process data product, not source
code. Do not commit proposal data files to Git. Record schema and behavioral
changes in this guide and cover them with unit tests in `tests/test_run_database.py`
and `tests/test_db_frames.py`.
