# XFEL010572 analysis status — 2026-10-02

## Executive summary

A reusable processing/database pipeline, corrected cumulative 2D CLCC-EMC reconstructions, geometric MCMC fits and pump–probe summaries exist. All-data, pumped and unpumped cumulative workflows have final assignments and model t-SNE embeddings at both bin4 radial ranges 40–400 and 80–400. Five selected-pattern 3D intensity volumes exist, but satisfactory particle reconstruction has not been established. Heterogeneity is a reported obstacle, not a quantitatively isolated cause. Delay analysis has not established a clear monotonic structural response. LLM-assisted analysis remains exploratory; there is no evidence here of a mature, scientifically validated autonomous SPI agent.

## Coverage and evidence rules

Searched all 45 local rollout JSONL files under `/home/szsdk/.codex/sessions` for p010572, XFEL010572, XFEL10572 and au_bipyramids, without restricting working directory. Eight files matched, including this audit. Read relevant user/assistant histories and cross-checked current code, manifests, Parquet rows and HDF5 structure. The July history appears twice with overlapping messages and the same embedded session ID; the state database identifies the resumed July 17 thread separately. Repeated claims are de-duplicated. Some July messages were replayed at July 17 06:41 UTC: that timestamp is not necessarily the original execution time.

Read the thread registry in `/home/szsdk/.codex/state_5.sqlite` in read-only mode: matching threads are not archived and their rollout paths exist. No separate `archived_sessions` directory was available. Other machines, accounts, deleted histories and cloud-only conversations are outside coverage. The storage/benchmark sessions in p002160 and the pipeline adaptation in p005682 were considered as related context, not counted as p010572 scientific results. No reconstruction, fitting or phasing was rerun. Existing working-tree changes were left intact. Artifact existence/completion is distinct from scientific validation; historical test counts below were reported in transcripts, not rerun in this audit.

### Rollout inventory

- `/home/szsdk/.codex/sessions/2026/09/05/rollout-2026-09-05T22-53-43-01a07359-3f2c-7053-8e74-78d8e7272926.jsonl` — embedded ID `01a07359-3f2c-7053-8e74-78d8e7272926`, cwd `/gpfs/exfel/u/scratch/SPB/201802/p002160/szsdk/fetch_data`, 968 extracted messages.
- `/home/szsdk/.codex/sessions/2026/09/14/rollout-2026-09-14T10-38-03-01a09f10-f20a-7313-bcb2-8e7b9f8a23cf.jsonl` — embedded ID `01a09f10-f20a-7313-bcb2-8e7b9f8a23cf`, cwd `/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/XFEL10572`, 18 extracted messages.
- `/home/szsdk/.codex/sessions/2026/09/01/rollout-2026-09-01T16-09-10-01a05d4d-6bbb-7001-ac93-a39b06d341e4.jsonl` — embedded ID `01a05d4d-6bbb-7001-ac93-a39b06d341e4`, cwd `/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/XFEL10572`, 113 extracted messages.
- `/home/szsdk/.codex/sessions/2026/09/12/rollout-2026-09-12T15-17-56-01a095c4-79a4-7842-83a8-856051ac6b6d.jsonl` — embedded ID `01a095c4-79a4-7842-83a8-856051ac6b6d`, cwd `/gpfs/exfel/u/scratch/SPB/201802/p002160/szsdk/fetch_data`, 22 extracted messages.
- `/home/szsdk/.codex/sessions/2026/07/14/rollout-2026-07-14T20-17-34-019f61d9-3c34-7920-ba50-f0b82d8ada52.jsonl` — embedded ID `019f61d9-3c34-7920-ba50-f0b82d8ada52`, cwd `/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/XFEL10572`, 432 extracted messages.
- `/home/szsdk/.codex/sessions/2026/07/17/rollout-2026-07-17T14-36-19-019f7013-e282-7fa2-86c5-48ecdb7e5524.jsonl` — embedded ID `019f7013-e282-7fa2-86c5-48ecdb7e5524`, cwd `/gpfs/exfel/u/scratch/SPB/202401/p005682/szsdk/neo5682`, 104 extracted messages.
- `/home/szsdk/.codex/sessions/2026/07/17/rollout-2026-07-17T08-41-43-019f6ecf-3dbc-73e2-9905-5324ec6ed6b1.jsonl` — embedded ID `019f61d9-3c34-7920-ba50-f0b82d8ada52`, cwd `/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/XFEL10572`, 602 extracted messages.
- `/home/szsdk/.codex/sessions/2026/10/02/rollout-2026-10-02T13-11-58-01a0fc50-53d9-73f1-b450-46691e48cc7e.jsonl` — embedded ID `01a0fc50-53d9-73f1-b450-46691e48cc7e`, cwd `/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/XFEL10572`, 3 extracted messages.

## Chronological consolidation

| Session / period (UTC) | Questions, decisions and observed status |
|---|---|
| July 14–17: `019f61d9-3c34-7920-ba50-f0b82d8ada52`; July 17 resume `019f6ecf-3dbc-73e2-9905-5324ec6ed6b1` | Ported p010482 into reusable Python/uv pipeline; REDU `is_hit` became authoritative; stable frame and EMC IDs plus typed run database. History reports 397 runs, 897,891 hits, cross-format agreement and no mismatches (not recounted today). Established X-ray wavelength 0.20664032 nm (6 keV), pump phase `pulse_id // 4`, scheduled state gated by run scheme. Corrected invalid v2 geometry and erroneous fitting length units; archived superseded fits. Real-frame CUDA smoke tests on V100/P100. Implemented five-fold and generalized bend/twist/truncation fits, viewers and pump–probe exports. |
| July 17–21, continuation of July histories | CLCC population exploration, 51,633-frame selection and bright 27,876-frame selection (`good_photon_count > 1500`); bin1/bin4 and radial-range experiments, 80 internal iterations, neighbourhood sizes 5,000 then 8,000, up to five generations. Recovered GPU aggregation scheduling and bin1 propagation failures without repeating completed stages. Added best orientation, fluence, runner-up and likelihood diagnostics; old assignment files cannot recover discarded orientation argmax. Historical full-suite reports rose to 79 passing tests. |
| August 1 / August 20, July continuation | Commit `e61b713` moved CLCC into its canonical package. Clarified frame → winning model → model t-SNE position: points are models, not frames; empty assignment groups are possible. August correspondence proposed pumped/delay-selected 2D and unpumped 3D for September; proposals alone are not completed runs. |
| September 1–4: `01a05d4d-6bbb-7001-ac93-a39b06d341e4` | Identified noncumulative regression: iteration-local models/IDs discarded historical winners. Implemented separate `clcc_emc2d_cumulative` with global model registry, cumulative winners/runners-up and explicit ID mapping. Initial all-data project `24358706`; missing likelihood-directory failure repaired from validation (`24359145` onwards). Historical 31 CLCC tests passed. Pumped/unpumped projects `24369754` / `24369808`; r80 submissions `24406860–24406907`. Separate per-delay EMC was discussed (18 delays, 848–4,796 pumped frames each), but deferred because each subset was smaller than the 8,000-pattern neighbourhood. Submitted 14,354-frame 3D run `24382643`; further 3D variants have artifacts even where their submission is not narrated. |
| September 14: `01a09f10-f20a-7313-bcb2-8e7b9f8a23cf` | Inspected completed old-selection MCMC. Mistaken rerun jobs `24666851`/`24666852` cancelled. Correct replacement used exactly pumped cumulative `pattern_16017.parquet`, 16,017 frames / 127 runs, job `24666897`. Session ended while running; today's result confirms full configured evaluation count. `apps/20260914.md` records six visually promising frame IDs, without establishing a population-wide accuracy metric. |
| October 2: SZ-73 audit | Checked all six cumulative final assignments, all three production fitting result sets, five 3D HDF5 volumes, existing statistics, viewers and provenance; wrote this report. |

## Verified artifacts

All paths below are relative to `/gpfs/exfel/u/scratch/SPB/202601/p010572/` unless explicitly stated.

| Artifact | Evidence / status |
|---|---|
| `szsdk/XFEL10572/README.md`, `docs/database.md`, `src/spb_pipeline/db/`, `vds/run_sample_info.parquet` | Implemented processing and centralized run/frame/EMC APIs. README reports 447 run records versus 397 processed full-detector runs; these are different populations. Original full-data processing audit is historical evidence, not a fresh scan of 397 CXI files. |
| `geom/det_260626_v3.h5`, `geom/det_260626_v3_bin4.h5`; `fitting/archive_invalid_v2_detector_20260716/` | Current detector convention: Ewald radius 8500; model length = physical nm / (0.20664032 × 8500). v2 and pre-correction fits are superseded. A selection path containing `det_v2` does not imply current fits used v2: verify detector provenance in `selection.yaml`. |
| `szsdk/XFEL10572/analysis/pump_laser_timing/pump_laser_timing.py` | Waveform timing investigation and pulse labels documented in README. State means scheduled pumping, not independent proof of delivery to sample. |
| `szsdk/XFEL10572/src/spb_pipeline/clcc_emc2d_cumulative/`, `tests/test_clcc_cumulative.py` | Corrected cumulative implementation exists in currently untracked source; documentation must not imply it is already committed. |

### Completed cumulative 2D workflows

Each has `iter0000` through `iter0004` assignment files and CLCC/t-SNE HDF5 products; final t-SNE has 2,304 model rows. Shared parameters: v3 bin4, 80 EMC iterations, five generations, 8,000-pattern neighbourhoods. All/pumped/unpumped counts partition 155,973 selected frames except nine unknown pump states.

| Workflow under `reconstruction/clcc_emc2d_cumulative/` | Final assignment rows | Models winning ≥1 frame | Final embedding |
|---|---:|---:|---|
| `au_bipyramids_30_100_full_det_v3_bin4_r40_400_p8000_g5_array` | 155,973 | 2,285 | (2304, 2), finite=True |
| `au_bipyramids_30_100_full_det_v3_bin4_r80_400_p8000_g5_array` | 155,973 | 2,127 | (2304, 2), finite=True |
| `au_bipyramids_30_100_pumped_full_det_v3_bin4_r40_400_p8000_g5_array` | 58,627 | 2,205 | (2304, 2), finite=True |
| `au_bipyramids_30_100_pumped_full_det_v3_bin4_r80_400_p8000_g5_array` | 58,627 | 1,683 | (2304, 2), finite=True |
| `au_bipyramids_30_100_unpumped_full_det_v3_bin4_r40_400_p8000_g5_array` | 97,337 | 2,282 | (2304, 2), finite=True |
| `au_bipyramids_30_100_unpumped_full_det_v3_bin4_r80_400_p8000_g5_array` | 97,337 | 1,929 | (2304, 2), finite=True |

Precise products per workflow: `model_registry/iter0004.parquet`, `iter0004/max_loglikeli.parquet`, `iter0004/loglikeli/cl.h5`; manifests are `dependency_jobs.yaml`. These establish completed products, not a biological/structural interpretation of t-SNE clusters. The latest selection/viewer uses r80. Earlier noncumulative products under `reconstruction/clcc_emc2d/` remain historical population explorations; use cumulative outputs for current comparisons.

### Completed MC fitting and analysis

| Fitting directory under `fitting/` | Current results and method |
|---|---|
| `au_bipyramids_selected_fivefold/` | Two result Parquets: 25,817 + 25,816 = 51,633 frames; convex pentagonal flat-tip bipyramid, 30 tetrahedra, length/diameter/tip/orientation/background. |
| `au_bipyramids_selected_generalized_s4/` | Same 51,633 frames; fixed five-edge, four-segment-per-half topology, 240 tetrahedra; length, middle/end radii, bend, twist, truncation and pose/background. |
| `au_bipyramids_pumped_full_pattern_16017_fivefold_20260914/` | `output/result_0000.parquet`: 16,017 rows. Selection is pumped r80 cumulative `pattern_16017.parquet`. No parameter-statistics CSV exports found here; finished fit still needs broader assessment. |

For all three, every `score_moment0` equals 1,024,000 = 2,000 steps × 512 samples/step: configured sampling completed, not proof of MCMC convergence or correct shape inference. Parameters/manifests: `selection.yaml`, `jobs.yaml`; results: `output/result_*.parquet`.

Generalized `parameter_statistics/parameter_summary.csv` has 12 descriptive parameters. Reported medians include length 87.64 nm, middle diameter 32.64 nm and absolute bend 37.18°; these are fit-derived descriptions under score filtering, not independently confirmed morphology. Default selection retains 46,470/51,633 fits, removing lowest 10% by score. Bound effects/model bias require scrutiny.

`pump_probe_statistics/` and `pump_probe_bright_statistics/` contain `within_run_effects.csv`, `condition_effects.csv`, coverage and join audits. Compare pump-on/off medians within run, stratified by delay and fluence. Join audit: 46,470 matched fits, 46,467 known conditions (17,445 on / 29,022 off); three unknown schemes excluded. Brightness audit: 13,253 above 4,000 GOOD-pixel photons (28.52%). Bright condition table contains 540 rows: nine parameters × 60 conditions. Historical analysis found no clear monotonic delay trend and mostly near-chance replicate direction agreement; this audit confirms tables exist but does not establish significance from isolated shifts. Most conditions have only two replicates; multiplicity, fit score and selection effects limit interpretation.

### Selected-frame 3D EMC: produced, scientifically unresolved

Each directory below contains `job.yaml`, `selection.parquet`, and `reconstruction.h5` with `(255,255,255)` intensity and initial/final fluence plus frame IDs. These are reciprocal-space intensity volumes, not validated real-space particle densities.

- `reconstruction/neoemc_3d/pattern_14354_bin4_3d_fluence_beta00001_q4to11_grid255_i80/`: 14,354 frames; finite intensity=True.
- `reconstruction/neoemc_3d/pattern_14354_bin4_3d_fluence_beta00001_q4to11_grid255_r80_400_i80/`: 14,354 frames; finite intensity=True.
- `reconstruction/neoemc_3d/pattern_14354_bin4_3d_fluence_beta0001_q4to5_grid255/`: 14,354 frames; finite intensity=True.
- `reconstruction/neoemc_3d/pattern_14354_bin4_3d_fluence_beta003_q4_grid255/`: 14,354 frames; finite intensity=True.
- `reconstruction/neoemc_3d/pattern_55634_bin4_3d_fluence_beta00001_q4to11_grid255_r80_400_i80/`: 55,634 frames; finite intensity=True.

First narrated attempt: β=0.03, ×1.5/5 iterations, fluence normalized to mean one then refined after five burn-in iterations, radius 40–400. Later manifests explore lower β, quaternion-resolution increases and radius 80–400. The 55,634-frame manifest specifies 80 iterations, β=1e-5, ×1.5/10 iterations, quaternion division starting at 4 and improved every 10 iterations, seed 333. The compact exploratory grid avoids native geometry's infeasible 1685³ grid. HDF5 presence/finite intensity do not prove convergence, resolution or particle homogeneity.

## Viewers, phasing and classification

- Repo apps: `szsdk/XFEL10572/apps/clcc_cumulative_reconstruction_viewer.py`, `apps/clcc_condition_distribution.py`, fitting/statistics viewers and `apps/view3d.py`. Shared copies exist at `szsdk/shared_notebooks/{clcc_cumulative_reconstruction_viewer.py,clcc_reconstruction_viewer.py,view3d.py}`; copies were not assumed identical.
- Frame → model assignment is maximum likelihood with in-plane orientation/fluence freedom; models are EMC estimates, not simple averages of the displayed unrotated frames. t-SNE coordinates belong to models and differ between independent workflows; comparing identical coordinates or IDs across runs is invalid without alignment.
- Manual t-SNE/model selection and exported `pattern_14354.parquet`, `pattern_55634.parquet`, `pattern_16017.parquet` are evidenced by manifests/selections/results. No independently validated particle-type classifier was established.
- September correspondence claims phasing of averaged models, and proposes individual-pattern phasing. This audit found no saved phased-density products or production phasing workflow in the inspected project/reconstruction trees. Reference `tmp/a/cl_RT13/manually_classify*.py` contains commented `phased_result` loading; upstream NeoEMC has experimental phase-retrieval code. These do not establish executed p010572 phasing. `view3d.py` displays intensity slices/isosurfaces. Averaged-model phasing remains unverified; individual-pattern phasing is planned, not demonstrated.

## Limitations and prioritized next steps

1. Freeze current cumulative selections/configurations and preserve provenance; review and commit cumulative/3D changes separately from other existing edits. Identify saved phasing outputs elsewhere if they exist and reconcile the correspondence claim.
2. Assess the completed 16,017-frame fit: inspect observed-versus-predicted patterns, score and bounds, orientation ambiguities, repeated-seed stability and sample convergence; compare five-fold/generalized models on matched data before interpreting parameters physically.
3. Compare pumped/unpumped populations within delay/fluence/run using occupancy and representative patterns. Account for independent embeddings, intensity distributions, unequal counts and uncertain laser delivery. Reassess run-level effect uncertainty and multiple comparisons before promoting isolated shifts to findings.
4. Select a demonstrably more homogeneous subset using size/shape/fit quality plus orientation coverage, then design a small 3D stability/resolution benchmark. Quantify heterogeneity separately from fluence, geometry, support and algorithm effects. No expensive rerun is authorized by this documentation task.
5. Decide whether delay-specific EMC is justified for 848–4,796-frame subsets; 8,000-pattern neighbourhoods cannot be used unchanged. Retain shared-model delay occupancy as a cheaper analysis route.
6. Treat VAE analysis and a reusable LLM-assisted SPI agent as future research. Define reproducible inputs, provenance, evaluation data and scientist review criteria before claiming validation.
