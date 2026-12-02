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
