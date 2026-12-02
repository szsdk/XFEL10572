# bp30 ground-state measurement input contract

CNI-153 freezes the CNI-151 bp30 frame inventory and the CNI-146 static
sample-union detector pair under
`assets/results/pr_assisted_3d/rebuild-v1/inputs/`. The inputs are calibrated
integer photon counts, reviewed geometry, frame identities, the confirmed
ASIC-72 exclusions and experimental metadata.

## Partition contract for CNI-154, CNI-155, CNI-157 and CNI-158

Ground state means a verified **scheduled pump-off pulse**. The frame metadata
and run log are cross-checked against the pulse schedule. A missing laser
scheme leaves the pump state unknown. Pump-on and unknown frames remain in the
audit inventory along with confirmed exclusions.

The unit of assignment is the entire `(run, train_id)` group. In each run,
rank eligible trains by SHA-256 of the UTF-8 string
`xfel10572-pr3d-inputs-v1:{run}:{train_id}`. Assign sorted ranks modulo five to
these fixed buckets:

| Bucket | Partition | Stream | Permitted use |
| --- | --- | --- | --- |
| 0 | evaluation | — | Frozen-model held-out scoring and evaluation |
| 1 | discovery | A | Characterization, seed and reference learning for A |
| 2 | discovery | B | Characterization, seed and reference learning for B |
| 3 | reconstruction | A | Reference-guided expansion and reconstruction for A |
| 4 | reconstruction | B | Reference-guided expansion and reconstruction for B |

Target shares are 20% each by train within a run. Frame counts and pulse
coverage follow from the train assignment. For a pooled production fit, both
discovery streams and both reconstruction streams are available. For independent
halves, use only same-stream discovery and reconstruction inputs throughout
learned characterization, selection, tuning, support and reconstruction. The
evaluation stream is held out from every scientific fit, gate, template,
initialization and model choice. Freeze predictors and the scoring protocol
before reading its photons. The contract is within-run holdout by train and
supports train-clustered uncertainty estimates. It provides limited evidence
about transport to new runs.

Each loadable partition table has the same schema and preserves the source
order. `run` (Int16), `emc_id` (Int64), and `frame_id` (UInt64) identify a
measurement. `train_id` and `pulse_id` are UInt64, with
`frame_id = (train_id << 12) | pulse_id`. `vds_id` (UInt64) is the original
VDS row. `pump_laser_on` is nullable Boolean. `pump_laser_scheme` (String),
`pulse_energy_uJ`, `delay_ps`, `laser_fluence_mj_cm2` and `transmission`
(Float64) describe experimental metadata. `partition` and `stream` are
strings, with a null stream in evaluation. The audit inventory also has a
Boolean `excluded_asic72` flag and null partition and stream for ineligible
frames. The assignment is independent of photon counts and structure.

## Use the frozen release

From the checkout root, use the project's locked uv environment and shared
`assets` backing store. In a new worktree, link `assets` and `.venv` to the
same paths in the primary project checkout if the links are absent. The
existing `env.sh` sets the checkout and maintained SPB pipeline import paths.

```sh
source runtime/tsne_2d_emc/env.sh
.venv/bin/python -m xfel10572.pr3d.inputs --partition discovery --stream A
.venv/bin/python -m xfel10572.pr3d.inputs --partition reconstruction --stream B --binning 1
```

```python
import emcfile as ef

from xfel10572.pr3d.inputs import InputRelease

release = InputRelease()
source = release.open("discovery", "A", binning=4)
counts, detector_3d, frame_ids = source.read(source.frames.head(16).select("frame_id"))
detector_2d = ef.project_detector_to_2d(detector_3d, pixel_space="real")
```

`read` accepts a table containing integer `frame_id` values and returns sparse
counts in request order, with the detector and ordered canonical IDs. Pass the
same release and partition when opening a later frame subset. The loader
rejects missing, duplicate and cross-partition IDs. Binning 1 and 4 share the
same frame identities and run-local offsets. The loader uses the maintained
`spb_pipeline.db.EMCDatabase` as `PatternSource` does, with the frozen full-run
offset index and the detector for the requested binning. Evaluation access
requires an explicit `release.open("evaluation")` call.

The default good-pixel support uses inclusive radii 40–400 in the stored 3D
coordinate system, before the optional real-pixel 2D projection. A study may
declare a different `radius=(inner, outer)` or request full good-pixel support
with `radius=None`. Match support for method comparisons and record it with
the downstream fit. At either binning, the returned counts are the original
integer observations. The stored detector `factor` is relative pixel exposure
for predicted counts. A bin4 factor sums the 16 native factors, and a cell
with any masked contributor loses both its total counts and its exposure from
the measured support. The loader preserves this scale by disabling emcfile's
mean-one normalization. Fluence, pulse-energy treatment and background belong
to the downstream model. The adapter does not apply them or reuse previously
computed quality features. A native annulus cuts on individual site centers,
so its support differs at the annulus and mask boundaries from the exact
native footprint of the bin4 annulus.

## Release contents and verification

| File | Content |
| --- | --- |
| `manifest.json` | Input allowlist, resolved paths and SHA-256, per-run bin1/bin4/VDS bindings, code and environment provenance, detector and partition coverage |
| `inventory.parquet` | All bp30 canonical indexed frames, including ASIC exclusions and out-of-scope pump states |
| `source_index.parquet` | Complete run-local pattern offsets, including unassigned and excluded frames |
| `discovery_a.parquet`, `discovery_b.parquet`, `reconstruction_a.parquet`, `reconstruction_b.parquet`, `evaluation.parquet` | Loadable, ordered frame tables |
| `detector.h5`, `detector_bin1.h5` | Byte-identical copies of the approved bp30 detector pair |
| `coverage.csv`, `coverage_pulses.csv` | Run, condition, pulse, train counts and missing pulse-energy diagnostics |
| `count_checks.csv` | Direct EMC row, summed native counts and matched loader count checks on bounded training photon probes |
| `SHA256SUMS` | Checksums for release files, including the manifest |

The freezer verifies the reviewed fingerprints, the full ordered identity
partition against the beamtime index and VDS metadata, and the 388 confirmed
exclusions across CNI-151. Hashing verifies the bytes of both calibrated EMC
files for each run. Header checks verify each run's dimensions. The count
audit decodes bounded discovery and reconstruction probes only. During
loading, release artifacts are checked against the manifest and each requested
run file is hashed on its first use by a measurement source. To verify the
release files independently:

```sh
(cd assets/results/pr_assisted_3d/rebuild-v1/inputs && sha256sum -c SHA256SUMS)
```

Rebuild into a fresh output directory under shared `assets/`. The builder
publishes the directory after its checks succeed.

```sh
source runtime/tsne_2d_emc/env.sh
.venv/bin/python runtime/pr_assisted_3d/inputs/freeze.py \
    --output assets/results/pr_assisted_3d/rebuild-v1/inputs-recheck
```
