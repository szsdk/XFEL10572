# p010572 hit index and raw acquisition accounting

The versioned index is `assets/results/run_resolution/v1/db.parquet`. It contains 897,891 REDU00 hits in 396 runs. Rebuilding the index from processed metadata reproduced every baseline key, type and row in order. The normalized run table agrees with the experiment log on all 447 runs. The 51-row difference is in `v1/runs.csv`, including sample labels, experimental conditions and source evidence.

| Outcome | Runs | Evidence |
|---|---:|---|
| Gain-specific darks | 42 | 8,257,920 distinct stored train/pulse identities. 8,256,160 have all 16 modules. Facility dark constant directories cover 36 runs. Runs 164–166 and 285–287 have raw data but no corresponding constant directory. The run 254 log warns that its shutter may have been open initially. |
| No detector images | 3 | Every indexed raw image count is zero for run 11 (HV off) and DAQ tests 162 and 163. Facility calibration found no trains to correct. |
| No lit frames for correction | 4 | Runs 4, 17, 113 and 371 each retained 352 raw frames. The lit-frame device selected zero frames in each run, and every calibration sequence recorded that correction was skipped. Run 4 was a DAQ test, run 17 a silver behenate geometry test, run 113 had its shutter closed, and run 371 was logged as having no sample. |
| Processed, zero canonical hits | 1 | Run 74 has 358,845 processed frames. Their train/pulse identities match the VDS, event file and REDU00. All have 16 raw modules. Both EMC files contain zero rows with the expected pixel dimensions. Per-frame pulse energy is missing throughout this run. |
| Blocked | 1 | Run 303 is logged as beam down. The facility raw, proc and red directories for the run are absent. No scratch REDU, VDS, event table, processed frame metadata or EMC file was found. Acquisition and selected-hit counts remain unknown. |

The later scratch REDU02 file flags one run 74 frame (VDS row 262011, train 2677187525, pulse 888, frame ID 10965760103288). The official `proc/r0074/*-REDU00-*.h5` stream has a zero at that identity. `alternative_redu02.csv` preserves the candidate. The maintained VDS generator reads REDU00, the exporter takes its true flags in VDS order, and the index builder consumes their contiguous run-local offsets. No native export or detector scope extension was required. Use of the alternate candidate in a future hit population would require separate selection provenance and detector validation.

## Load

From the checkout root, use `source runtime/tsne_2d_emc/env.sh` and `.venv/bin/python`. The shared backing directory is `/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/env/assets/results/run_resolution/v1`. On this workspace a fresh worktree can attach the existing environment and assets with these commands.

```bash
project=/home/szsdk/projects/p10572/XFEL10572
test -e .venv || ln -s "$project/.venv" .venv
test -e assets || ln -s "$project/assets" assets
source runtime/tsne_2d_emc/env.sh
```

```python
from pathlib import Path
import polars as pl
from spb_pipeline.db.emc import BIN1_PIXELS, BIN4_PIXELS, EMCDatabase
from xfel10572.raw_acquisition import read_raw_module

beam = Path("/gpfs/exfel/u/scratch/SPB/202601/p010572")
release = Path("assets/results/run_resolution/v1")
index = pl.read_parquet(release / "db.parquet")
ids = index.head(1).select("frame_id")
native = EMCDatabase(beam / "emc", BIN1_PIXELS, index).query(ids)
coarse = EMCDatabase(beam / "emc/bin4", BIN4_PIXELS, index).query(ids)
conditions = pl.scan_parquet("assets/results/bin4_cleanup/v1/index.parquet")
# Same canonical keys, with train/pulse, sample and experimental metadata.
metadata = conditions.join(ids.lazy(), on="frame_id", how="semi").collect()

# An uncalibrated module with both raw planes, addressed by facility identity.
raw = read_raw_module(release, run=1, train_id=2675195880, pulse_id=0, module=0)
assert raw.shape == (2, 512, 128)
```

The raw locator is independent of the hit index. For a run, `raw/rNNNN/chunks.csv` identifies the module, sequence, file and valid image count. `trains.parquet` gives the HDF5 start row and count per module/train. Join its `pattern` to `pulses.parquet` to obtain the ordered pulse IDs for that slice. The reader checks the stored train and pulse at the resulting offset. A missing module has no locator. Partial module coverage occurs in runs 44, 74, 256, 285 and 331. Representative raw reads succeeded in all 47 runs with stored detector images.

## Counts and provenance

- `raw_stored_frames` counts distinct train/pulse pairs present on at least one AGIPD module after DAQ reduction. `raw_complete_frames` counts those present on all 16. The audit followed valid `INDEX/flag`, `first` and `count` entries in every module chunk, checked each train ID against the image rows, excluded allocation padding and verified unique identities within each module.
- `lit_device_frames` counts frame slots reported by the facility LITFRM device before pulse reduction. `lit_device_selected` counts its selected slots. These fields are blank when no device source was found. The dark runs have stored counts only. Earlier physical exposures discarded before storage cannot be enumerated from detector rows.
- `processed_frames` counts canonical processed detector metadata rows, and `hit_selected` counts measured REDU00 hits. A blank hit count means there is no decision stream. `indexed_frames` is the observed number of canonical hit-index rows for the run. The report directory and gain-specific calibration paths in the table identify the facility evidence.
- `baseline.parquet` is a read-only byte copy of the authoritative input, SHA-256 `d8e7a7257052f058a1f12c10aa1d3fcb768588a4313215f18ee11f95029a8dbd`. The separate rebuilt `db.parquet` has SHA-256 `9c6615076207cc9ff90e4d987d619133eceece9d70ae23961e6962e5190c2e5c`. The maintained builder validated both EMC headers and the full run-local offset interval for each indexed run. Direct reads of the first and last indexed frames reproduced every coarse pixel by summing native 4 × 4 blocks.
- `sources.json` contains whole-file hashes for the baseline, run log, normalized metadata, study inputs, checked calibration reports, run 74 metadata/decisions and the maintained code/config. It pins the sealed CNI-146 manifest, whose evidence covers native/bin4 alignment on all baseline hits. CNI-146 code revision is `ff43a026d5394b96f0a8391534e62f8ca8b476bd`, and the beamtime pipeline is `02245f26a1c3554077b82ab35c779565624435ee`.
- The 3,152 raw detector chunks total 36.2 TB. Their checksums cover the typed HDF5 vectors used to resolve identities and offsets. File paths and byte sizes are recorded alongside. Lit-device fingerprints cover the decision and train-index vectors. The audit read selected pixel payloads, with fingerprints in `raw_reader_checks.csv`. `SHA256SUMS` covers every release product, including the source manifest and locator tables.

## Reproduce

Run from the checkout root with the shared environment activated as above. Use fresh sibling directories under the study root. The final rename publishes a fully validated release. The maintained Parquet writer can produce different file bytes on independent builds. The comparison verifies both manifests, requires a byte-identical baseline snapshot, and checks column order, data types, row order and values for re-encoded tables.

```bash
(cd assets/results/run_resolution/v1 && sha256sum --quiet -c SHA256SUMS)
root=assets/results/run_resolution
.venv/bin/python runtime/run_resolution/build.py raw "$root/.rebuild"
.venv/bin/python runtime/run_resolution/build.py publish "$root/.rebuild" --output "$root/v1-reproduced"
.venv/bin/python runtime/run_resolution/compare.py "$root/v1" "$root/v1-reproduced"
```

**Proposed project description note.** Use `assets/results/run_resolution/v1/db.parquet` for the 897,891 canonical hits in 396 runs. Its sibling `runs.csv` accounts for the other 51 logged runs, including the missing source for run 303. Raw calibration and control locators are under `v1/raw/`.
