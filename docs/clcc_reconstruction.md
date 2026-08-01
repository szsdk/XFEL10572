# Iterative 2D EMC and CLCC reconstruction

This is the reusable p010572 adaptation of the p010482 runtime:

`/gpfs/exfel/u/scratch/SPB/202601/p010482/szsdk/xfel10482/szsdk/runtime/clcc_kcsa_s3_50ms`

The reference is read-only. Its CUDA EMC, likelihood, and common-line code was
maintained in `spb_pipeline.clcc_emc2d`. Proposal paths, frame
selection, the EMC database, and JobHelper manifests are now generated from
configuration instead of being hard-coded.

## Purpose of CLCC

CLCC means common-line cross-correlation. It complements EMC:

1. Multi-model 2D EMC reconstructs many candidate diffraction models.
2. Full-dataset likelihood scoring assigns every selected pattern to its most
   likely candidate model.
3. CLCC measures common-line similarity between models and embeds the resulting
   features in two dimensions with t-SNE.
4. Each pattern inherits its best model's t-SNE coordinate. The next EMC
   iteration reconstructs local neighbourhoods from this map.

The imported CLCC settings are:

- models responsible for 90% of best-likelihood assignments form the important
  comparison set;
- common-line radius range 20–150 detector pixels;
- 70 radial and 100 angular samples;
- CUDA common-line calculation;
- two-component t-SNE;
- non-finite CLCC rows are excluded from later neighbourhood sampling.

## Environment and commands

Run from the project root and keep the uv cache outside `$HOME`:

```bash
cd /gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/XFEL10572
export UV_CACHE_DIR=/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/.uv-cache
uv sync
```

The reusable commands are:

- `spb-emc-db`: build and validate the EMC frame index;
- `spb-clcc-prepare`: prepare the initial multi-model EMC jobs;
- `spb-clcc-likelihood`: prepare likelihood jobs and their dependent CLCC job;
- `spb-clcc-next`: prepare the next t-SNE-neighbourhood EMC iteration.

## EMC database prerequisite

```bash
uv run spb-emc-db --config configs/current.toml
```

This reads hit rows (non-null `emc_id`) from `vds/rNNNN_proc.parquet`, verifies
contiguous per-run EMC IDs, and checks exact bin1 and bin4 file pattern counts.
It atomically writes:

`/gpfs/exfel/u/scratch/SPB/202601/p010572/emc/db.parquet`

The database built on 2026-07-15 contains 897,891 patterns. The Python API is
`spb_pipeline.db.EMCDatabase`; selections can use either `frame_id` or
`(run, emc_id)`. The old `spb_pipeline.reconstruction.database` import remains
as a compatibility shim for saved JobHelper payloads.

## Current dataset and detector

The active workflow label is `au_bipyramids_30_100_det_v3`. It selects the
exact `Au bipyramids 30-100` label from `vds/run_sample_info.parquet`: 155,973
unique hitFlag patterns from 128 runs. The resolved run list is recorded in
`selection.yaml`. The 32 initial chunks contain 4,874 or 4,875 patterns and
cover the selection exactly once.

The reconstruction uses bin4 EMC patterns and the corrected v3 detector:

`/gpfs/exfel/u/scratch/SPB/202601/p010572/geom/det_260626_v3_bin4.h5`

This detector has 65,536 pixels and an Ewald radius of 8,500 detector pixels.
The old `det_v2` workflow is retained only as historical output and must not be
used for scientific interpretation because its detector geometry is invalid.

The real-space-indexed workflow uses `pixel_space = "real"` for both EMC
reconstruction and full-dataset likelihood scoring. This convention is a
validated field in every JobHelper payload; reciprocal-space scoring of a
real-space-indexed model is rejected. A mismatch found on 2026-07-17 produced
103×103 reconstruction models but 503×503 likelihood detector coordinates and
therefore assigned all 155,973 frames to model 0. Those invalid downstream
outputs are preserved under
`au_bipyramids_30_100_det_v3_realspace/invalid_coordinate_mismatch_20260717`.

## Initial EMC iteration

The initial population can be selected either from a sample name in the typed
run database or from a reviewed Parquet table containing a unique `hit_id`
column. Selected hit IDs are validated against `emc/db.parquet` before any
manifest is written. For example:

```bash
uv run spb-clcc-prepare \
  --config configs/current.toml \
  --selected-hits /path/to/selected_hits.parquet \
  --label my_selected_reconstruction \
  --datasets 32 --models-per-job 8 --iterations 80 --seed 733
```

The command refuses to overwrite an existing iteration-0 workflow.

```bash
uv run spb-clcc-prepare \
  --config configs/current.toml \
  --run-database /gpfs/exfel/u/scratch/SPB/202601/p010572/vds/run_sample_info.parquet \
  --sample 'Au bipyramids 30-100' \
  --label au_bipyramids_30_100_det_v3 \
  --datasets 32 --models-per-job 8 --iterations 80 --seed 333

manifest=/gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/clcc_emc2d/au_bipyramids_30_100_det_v3/iter0000/jobs.yaml
uv run jh project from-config "$manifest" - run
uv run jh project from-config "$manifest" - run --nodry
```

This makes 32 balanced disjoint frame chunks and eight models per job: 256
initial models. For the corrected v3 rerun, initial jobs
`23639107`–`23639138` completed on 2026-07-17.

Model validation is based on the fraction of nonzero pixels inside the largest
centred disk of each reconstructed model. A model must be finite and have at
least 80% nonzero disk coverage. This replaces the old fixed limit of 40,980
zero pixels, which was tied to the 339×339 v2 output and incorrectly rejected
every 503×503 v3 model because it counted structural corner pixels.

## Likelihood and CLCC

Run this after an EMC iteration finishes:

```bash
uv run spb-clcc-likelihood au_bipyramids_30_100_det_v3 \
  --config configs/current.toml --iteration 0

manifest=/gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/clcc_emc2d/au_bipyramids_30_100_det_v3/iter0000/loglikeli_jobs.yaml
uv run jh project from-config "$manifest" - run
uv run jh project from-config "$manifest" - run --nodry
```

The manifest contains 32 likelihood jobs and one CLCC job with an `afterok`
dependency on all scorers.

Each likelihood worker now preserves the best sampled in-plane orientation for
every pattern/model pair. The iteration-level `max_loglikeli.parquet` keeps the
orientation and other diagnostics from the winning model row:

| Column | Meaning |
| --- | --- |
| `hit_id` | Stable input-frame identifier |
| `model_id` | Model with the greatest marginal likelihood |
| `loglikeli` | Marginal model log likelihood (log-sum-exp over orientations) |
| `inplane_orientation_id` | Best NeoEMC in-plane quaternion index, zero based |
| `inplane_orientation_count` | Number of uniformly sampled orientations |
| `inplane_orientation_rad`, `inplane_orientation_deg` | Angle `2π × id / count`, in NeoEMC's model-to-pattern rotation convention, modulo one turn |
| `orientation_loglikeli` | Log likelihood at the single best orientation |
| `orientation_loglikeli_gap` | Marginal likelihood minus best-orientation likelihood; a larger value indicates likelihood spread over more sampled angles |
| `likelihood_beta` | Tempering beta used during likelihood evaluation |
| `fluence_scale` | Per-pattern fluence scale fitted for the winning model |
| `photon_count` | Good-pixel photon count used by the likelihood calculation |
| `second_model_id`, `second_loglikeli` | Runner-up model and its marginal likelihood |
| `model_loglikeli_gap` | Best minus runner-up marginal likelihood; a larger value indicates a less ambiguous model assignment |
| `models_evaluated` | Number of distinct candidate models scored for the pattern |

The same numeric assignment fields are copied into `loglikeli/cl.h5` for
consumers that already read that file. Angles refer to the discrete sampled
grid, not a continuous orientation refinement. Existing likelihood Parquets
created before this schema change can still be aggregated, but their discarded
orientations cannot be recovered: rerun the likelihood stage to populate the
new columns.

After this stage, `loglikeli/cl.h5` contains:

| Dataset | Iteration-0 shape | Meaning |
| --- | ---: | --- |
| `clcc` | `(256, 182)` | Common-line feature vectors |
| `tsne` | `(256, 2)` | Model embedding |
| `pattern_tsne` | `(155973, 2)` | Pattern coordinates inherited from models |
| `hit_id` | `(155973,)` | Stable frame IDs |

All iteration-0 values were finite in the completed v3 workflow.

## Completed corrected-v3 workflow

The three-generation v3 workflow completed on 2026-07-17:

| Stage | Slurm jobs | Models | Assignments | CLCC shape |
| --- | --- | ---: | ---: | ---: |
| `iter0000` reconstruction | `23639107`–`23639138` | 256 | — | — |
| `iter0000` likelihood/CLCC | `23639231`–`23639263` | 256 | 155,973 | `(256, 182)` |
| `iter0001` reconstruction | `23639281`–`23639408` | 512 | — | — |
| `iter0001` likelihood/CLCC | `23639464`–`23639496` | 512 | 155,973 | `(512, 355)` |
| `iter0002` reconstruction | `23639522`–`23639649` | 512 | — | — |
| `iter0002` likelihood/CLCC | `23639713`–`23639745` | 512 | 155,973 | `(512, 368)` |

All 288 reconstruction jobs and 99 likelihood/CLCC jobs (387 total) completed
successfully.
Every reconstructed model passed finite/disk-coverage validation, every
iteration contains exactly 155,973 assignments, and all numeric arrays in the
three `cl.h5` files are finite. Terminal state and JobHelper provenance are in
`sequence_state.json`.

## Later iterations

### Single-submission array workflow

For new reconstructions, `spb-clcc-array` replaces the resident
`spb-clcc-run` monitor. Reconstruction and full-dataset likelihood workers are
Slurm arrays; preparation, validation, and CLCC aggregation are ordinary jobs.
Every edge is an `afterok` dependency, so JobHelper submits the entire graph in
one command and Slurm advances it only after the preceding job or complete
array succeeds.

CLCC aggregation calls CuPy and therefore must run on a GPU node. The array
workflow applies the `upex,allgpu` partition and `GPU,A100|V100|P100`
constraint to this non-array stage as well as to reconstruction and likelihood
workers. To recover only a failed CLCC stage while retaining its completed
likelihood chunks, regenerate the manifest with `spb-clcc-array` and run:

```bash
uv run jh project from-config "$manifest" - run \
  --reruns=iter0002_clcc --run_following=false --nodry
```

### Native-resolution bin1 runs

Both `spb-clcc-prepare` and `spb-clcc-array` accept `--bin 1` or `--bin 4`.
Bin1 selects the unbinned EMC files and `detector_file`; bin4 selects the
`emc/bin4` files and `reconstruction_detector_file`. Pass the same binning to
both commands. Radial cutoffs use detector-pixel coordinates, so multiply
bin4 cutoffs by four when the intention is to preserve the same physical
detector region at bin1.

The expanded-support rerun uses label
`au_bipyramids_30_100_det_v3_r0_350_array`. Its likelihood parameters were
chosen from 5,000 reproducibly sampled hit patterns and the v3 bin4 detector:

| Native radius | Valid pixels | Fraction of photons on all valid pixels | Interpretation |
| ---: | ---: | ---: | --- |
| `15–250` | 7,518 | 91.19% | Previous cutoff |
| `0–350` | 14,850 | 93.05% | Selected compromise; retains weak high-q structure |
| `0–500` | 31,398 | 96.30% | Over four times as many pixels as the old cutoff |

The first valid v3 bin4 pixel is at radius 31.10, so lowering the minimum from
15 to 0 does not admit beam-centre pixels; it simply makes the detector mask
authoritative. Above roughly radius 350, the sampled radial mean approaches a
flat background floor near 0.01 photon per pixel per frame. Extending to 500
would therefore more than double the selected pixel count again for only 3.25
percentage points of additional photons. Both reconstruction and likelihood
use the shared `0–350` selector and produce a 143×143 real-pixel model grid.
The sampled radial totals are preserved in
`reconstruction/clcc_emc2d/radial_profile_v3_bin4_5000.npz`.

Prepare iteration 0 and the complete three-generation graph with:

```bash
uv run spb-clcc-prepare \
  --config configs/current.toml \
  --run-database /gpfs/exfel/u/scratch/SPB/202601/p010572/vds/run_sample_info.parquet \
  --sample 'Au bipyramids 30-100' \
  --label au_bipyramids_30_100_det_v3_r0_350_array \
  --datasets 32 --models-per-job 8 --iterations 80 --seed 333 \
  --minimum-detector-radius 0 --maximum-detector-radius 350

uv run spb-clcc-array au_bipyramids_30_100_det_v3_r0_350_array \
  --config configs/current.toml --generations 3 \
  --datasets 128 --patterns-per-dataset 15000 \
  --models-per-task 4 --reconstruction-iterations 80 \
  --sigma 0.5 --seed 333 \
  --minimum-detector-radius 0 --maximum-detector-radius 350 \
  --inplane-rotations 367 --likelihood-beta 1
```

Submit all six arrays and eight dependent jobs with one JobHelper command:

```bash
manifest=/gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/clcc_emc2d/au_bipyramids_30_100_det_v3_r0_350_array/dependency_jobs.yaml
uv run jh project from-config "$manifest" - run --nodry
```

The 2026-07-20 submission is recorded by JobHelper in
`log/project/23666988.json`:

| Generation | Reconstruction | Validation | Likelihood | CLCC |
| --- | ---: | ---: | ---: | ---: |
| `iter0000` | `23666988[0-31]` | `23666989` | `23666990[0-31]` | `23666991` |
| `iter0001` | `23666993[0-127]` | `23666994` | `23666995[0-31]` | `23666996` |
| `iter0002` | `23666998[0-127]` | `23666999` | `23667000[0-31]` | `23667001` |

Jobs `23666992` and `23666997` prepare the iteration-1 and iteration-2
t-SNE-neighbourhood pattern selections, respectively.

#### Bright-pattern reconstruction (`good_photon_count > 2000`)

The strict good-pixel selection contains 21,588 of the 155,973
`Au bipyramids 30-100` patterns (13.84%) across all 128 runs. A good-photon
count is the bin4 sparse EMC sum over pixels marked `GOOD` in
`det_260626_v3_bin4.h5`; the selection uses `> 2000`, not `>= 2000`. The
smallest retained count is therefore 2,001. Frame identity and the audited
count are stored in:

```text
/gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/clcc_emc2d/selections/au_bipyramids_30_100_good_photons_gt2000.parquet
```

The fresh workflow label is
`au_bipyramids_30_100_gt2000_det_v3_r0_350_array`. It uses the same v3
detector, `0–350` radial selection, 367 likelihood orientations, three CLCC
generations, and 15,000-pattern local neighbourhoods:

```bash
selection=/gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/clcc_emc2d/selections/au_bipyramids_30_100_good_photons_gt2000.parquet
label=au_bipyramids_30_100_gt2000_det_v3_r0_350_array

uv run spb-clcc-prepare --config configs/current.toml \
  --selected-hits "$selection" --label "$label" \
  --datasets 32 --models-per-job 8 --iterations 80 --seed 333 \
  --minimum-detector-radius 0 --maximum-detector-radius 350

uv run spb-clcc-array "$label" --config configs/current.toml \
  --generations 3 --datasets 128 --patterns-per-dataset 15000 \
  --models-per-task 4 --reconstruction-iterations 80 \
  --sigma 0.5 --seed 333 \
  --minimum-detector-radius 0 --maximum-detector-radius 350 \
  --inplane-rotations 367 --likelihood-beta 1

manifest=/gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/clcc_emc2d/$label/dependency_jobs.yaml
uv run jh project from-config "$manifest" - run --nodry
```

The 2026-07-20 submission is recorded in `log/project/23667832.json`:

| Generation | Reconstruction | Validation | Likelihood | CLCC |
| --- | ---: | ---: | ---: | ---: |
| `iter0000` | `23667832[0-31]` | `23667833` | `23667834[0-31]` | `23667835` |
| `iter0001` | `23667837[0-127]` | `23667838` | `23667839[0-31]` | `23667840` |
| `iter0002` | `23667842[0-127]` | `23667843` | `23667844[0-31]` | `23667845` |

Jobs `23667836` and `23667841` prepare the later-iteration pattern
neighbourhoods.

The resulting dependency chain is:

```text
reconstruction array → validate models → likelihood array → CLCC
    → prepare next patterns → reconstruction array → ...
```

An `afterok` dependency on an array waits for every array task. If any task
fails, downstream jobs remain blocked and are removed automatically by
Slurm's `kill-on-invalid-dep` behavior. No coordinator process needs to remain
running after submission.

### Run several generations in one command

`spb-clcc-run` is the legacy monitored coordinator for a multi-generation workflow.
It submits every reconstruction and likelihood/CLCC manifest through
JobHelper, waits for Slurm to report successful completion, then creates the
next data-dependent t-SNE neighbourhoods. State is written atomically to
`<workflow>/sequence_state.json`, so the same command safely resumes after a
terminal disconnect or coordinator restart and adopts matching jobs that were
submitted previously.

Prepare iteration 0 once, then run three generations (`iter0000` through
`iter0002`) with:

```bash
uv run spb-clcc-run au_bipyramids_30_100_det_v3 \
  --config configs/current.toml \
  --generations 3 \
  --datasets 128 --patterns-per-dataset 15000 \
  --models-per-job 4 --reconstruction-iterations 80 \
  --sigma 0.5 --seed 333
```

The coordinator exits immediately on a failed, cancelled, timed-out, or
out-of-memory Slurm job. Rerun the same command after correcting/resubmitting
the failed stage. To inspect the saved stage without waiting or submitting a
new stage:

```bash
uv run spb-clcc-run au_bipyramids_30_100_det_v3 \
  --config configs/current.toml --generations 3 --status-only
```

Likelihood scoring exposes its numerical controls instead of relying on
runner constants:

| Option | Default | Meaning |
| --- | ---: | --- |
| `--minimum-detector-radius` | `15` | Exclude detector pixels with smaller native-coordinate radius |
| `--maximum-detector-radius` | `250` | Exclude detector pixels with larger native-coordinate radius |
| `--inplane-rotations` | `367` | Uniformly sampled in-plane orientations |
| `--likelihood-beta` | `1` | Poisson likelihood inverse-temperature multiplier |
| `--parquet-compression-level` | `9` | Zstandard output compression level, from 1 to 22 |

The radius cuts are applied to coordinates read from the detector file before
conversion to the shared 2D real-pixel convention. The minimum is inclusive at
its boundary (`radius == minimum` is retained), as is the maximum. For example:

```bash
uv run spb-clcc-run au_bipyramids_30_100_det_v3 \
  --config configs/current.toml --generations 3 \
  --minimum-detector-radius 20 --maximum-detector-radius 240 \
  --inplane-rotations 720 --likelihood-beta 0.8
```

The standalone `spb-clcc-likelihood` generator uses the same option names,
except that its beta option is named `--beta`. All values are serialized into
each JobHelper job configuration for reproducibility. Programmatic callers can
set either detector radius to `None` to disable that cutoff.

Before likelihood scoring, reconstructed models pass finite-value and
zero-pixel quality checks. Rejected models are recorded by their original ID;
accepted models are written to `models_validated/models.parquet`, assigned
contiguous likelihood IDs, and retain `source_model_id` for provenance.

Iteration 1 was generated using the reference strategy:

```bash
uv run spb-clcc-next au_bipyramids_30_100_det_v3 \
  --config configs/current.toml --iteration 1 \
  --datasets 128 --patterns-per-dataset 15000 \
  --models-per-job 4 --reconstruction-iterations 80 \
  --sigma 0.5 --seed 333

manifest=/gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/clcc_emc2d/au_bipyramids_30_100_det_v3/iter0001/jobs.yaml
uv run jh project from-config "$manifest" - run
uv run jh project from-config "$manifest" - run --nodry
```

The generator adds Gaussian t-SNE noise with σ = 0.5, chooses a random centre,
and selects its 15,000 nearest patterns with a KD-tree. The 128 jobs reconstruct
four models each, giving 512 candidates.

After iteration 1 completes, repeat the two operations:

```bash
# Score and cluster iteration 1.
uv run spb-clcc-likelihood au_bipyramids_30_100_det_v3 --iteration 1
manifest=/gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/clcc_emc2d/au_bipyramids_30_100_det_v3/iter0001/loglikeli_jobs.yaml
uv run jh project from-config "$manifest" - run
uv run jh project from-config "$manifest" - run --nodry

# Only after iter0001/loglikeli/cl.h5 is valid, prepare iteration 2.
uv run spb-clcc-next au_bipyramids_30_100_det_v3 --iteration 2
manifest=/gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/clcc_emc2d/au_bipyramids_30_100_det_v3/iter0002/jobs.yaml
uv run jh project from-config "$manifest" - run
uv run jh project from-config "$manifest" - run --nodry
```

Do not prepare iteration `N+1` until iteration `N/loglikeli/cl.h5` is complete
and validated. Always dry-run regenerated JobHelper manifests before submission.

## Output layout

```text
reconstruction/clcc_emc2d/<label>/
├── selection.yaml
├── frame_id.parquet
├── chunks/                         full-dataset frame chunks
├── iter0000/
│   ├── jobs.yaml
│   ├── models/*.parquet
│   ├── loglikeli_jobs.yaml
│   ├── loglikeli/*.parquet
│   ├── loglikeli/cl.h5
│   └── max_loglikeli.parquet
└── iter0001/
    ├── patterns/*.parquet          local t-SNE selections
    ├── jobs.yaml
    └── models/*.parquet
```

Slurm stdout is written to `log/slurm/<job-id>.out`.

## Reconstruction viewer

The Marimo app `apps/clcc_reconstruction_viewer.py` is adapted from the 10482
`recon_viewer.py`. It discovers iterations containing models, `cl.h5`, and
`max_loglikeli.parquet`, and uses the active configuration for the detector,
EMC database, and reconstruction directory. It provides model browsing, an
interactive t-SNE selection, and random raw-frame inspection for the selected
models.

Launch it as a normal Python script (no Marimo editor required):

```bash
UV_CACHE_DIR=/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/.uv-cache \
  uv run apps/clcc_reconstruction_viewer.py
```

To modify the notebook interactively instead:

```bash
uv run marimo edit apps/clcc_reconstruction_viewer.py
```

## Condition-dependent t-SNE populations

Use `apps/clcc_condition_distribution.py` to compare pattern populations under
different pump states, delays, and fluences:

```bash
uv run marimo edit apps/clcc_condition_distribution.py
```

The app builds shared 2D t-SNE histograms and shows absolute counts,
within-condition density, log2 spatial enrichment, standardized Pearson
residuals, and a direct normalized hotspot-change map. The global chi-square
test and Cramér's V use raw occupied-bin counts; adjustable Gaussian smoothing
affects visualization only. Run it without the editor to export the default
pump-state comparison for the newest complete iteration:

```bash
uv run apps/clcc_condition_distribution.py
```

Exports are grouped by condition dimensions below
`<iteration>/condition_distribution/`. Frame-level p-values are screening
statistics: patterns from the same run are correlated, so effect size and
spatial consistency should be reviewed before interpreting a difference as a
pump response.

## Validation before advancing

1. Confirm all reconstruction/likelihood jobs are `COMPLETED` with exit code
   `0:0`.
2. Check the expected unique model IDs and finite model arrays.
3. Apply the 40,980 zero-pixel rejection criterion.
4. Confirm every likelihood chunk exists before accepting CLCC output.
5. Check that `cl.h5` contains `clcc`, `tsne`, `pattern_tsne`, and `hit_id`.
6. Confirm enough finite `pattern_tsne` rows remain for the requested local
   sample size.
