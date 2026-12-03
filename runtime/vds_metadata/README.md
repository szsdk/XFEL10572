# VDS metadata

The builders and JobHelper commands come from `archive/main@02245f2`. Run these commands from the project root with `assets/` pointing to the shared project assets. The default configuration reads `assets/run_info.csv`, the processed beamtime CXIs, and the per-run event HDF5 files. Both builders write Zstandard-compressed Parquet under `assets/results/vds_metadata/vds/`.

```bash
uv run spb-run-db
POLARS_MAX_THREADS=2 uv run spb-vds-meta --num-proc 4
```

The first command writes one typed row per run to `run_sample_info.parquet`, sorted by run number. The second writes one `rNNNN_proc.parquet` per CXI, in CXI frame order. Use `--runs 155 156` to rebuild selected runs and `--force` to replace existing frame files. Both commands accept `--config`. Relative paths in the TOML resolve from the config file's directory.

Each frame retains its VDS row index. Only hits receive a run-local `emc_id`, numbered from zero in VDS order. Event data must match both train and pulse IDs in order. A missing event file produces nulls in the two fixed-width event columns. Stored CXI pump states take precedence. For a CXI without stored states, the run-log scheme is indexed by `(pulse_id // 4) % pattern_length`. A blank scheme yields null pump states.

```python
from xfel10572.vds import scan_frame_metadata
from xfel10572.vds.config import load_config

metadata = load_config().metadata_dir
all_frames = scan_frame_metadata(metadata)
subset = scan_frame_metadata(metadata, runs=[155, 156])
```

## Batch production

Build the run table first. Generate the JobHelper manifest from the same config and preview the Slurm array. Add `--nodry` to the final command to submit it. The manifest generator accepts `--runs` and `--force`. The TOML controls the partition, time, memory, and array concurrency.

```bash
manifest=assets/results/vds_metadata/jobs.yaml
uv run spb-vds-meta-jobs --output "$manifest"
uv run jh project from-config "$manifest" - run
```

## Archive comparison

The verifier checks that the processed CXIs, rebuilt frame tables, and archived frame tables cover exactly the same runs. It compares the run table and each frame table in stored order, with exact column names, data types, values, and null positions.

```bash
POLARS_MAX_THREADS=4 uv run python runtime/vds_metadata/verify.py \
    --archive /gpfs/exfel/u/scratch/SPB/202601/p010572/vds
```

The full p010572 comparison matched all 447 run records (18 columns) and all 270,712,719 frames from 397 CXIs (13 columns). This includes 10,126,624 frames with unknown pump state and 102,141,575 frames from the 148 runs without an event file.
