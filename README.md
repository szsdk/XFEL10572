# XFEL10572

## Run and frame metadata

The shared directory `assets/results/vds_metadata/vds/` contains two Parquet products for p010572.

| File | Coverage | Use |
| --- | --- | --- |
| `run_sample_info.parquet` | 447 run-log entries, one row per run | Look up sample, run conditions, pump scheme, fluence, and delay by `run`. |
| `rNNNN_proc.parquet` | 270,712,719 frames across 397 processed CXIs | Read frame identifiers, hit flags, pulse energies, lit-pixel counts, and pump states in CXI order. |

Join the tables on `run`. Within a run, `vds_id` is the zero-based CXI row and `emc_id` indexes hit frames only. A null `pump_laser_on` means the state is unknown. The event columns are null for runs without event data.

Use the Polars lazy reader to select runs and columns. Build commands, a reader example, and the exact archive comparison are in the [VDS metadata guide](runtime/vds_metadata/README.md).
