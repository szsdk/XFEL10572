# `spb_pipeline.clcc_emc2d`

This package owns the complete iterative two-dimensional EMC and common-line
cross-correlation (CLCC) workflow. It is intentionally separate from the
general `spb_pipeline.reconstruction` utilities because it contains its own
data contracts, GPU workers, iteration state, and Slurm dependency graph.

Start here before changing this package. The beamtime-specific operating record
and completed-run commands remain in [`docs/clcc_reconstruction.md`](../../../docs/clcc_reconstruction.md).

## Mental model

One generation has four ordered stages:

```text
selected frames
    -> many GPU EMC workers
    -> validate and renumber reconstructed models
    -> many GPU likelihood workers
    -> one GPU CLCC aggregation
         -> max_loglikeli.parquet
         -> loglikeli/cl.h5 (CLCC features and t-SNE coordinates)
```

For generation `N > 0`, local neighbourhoods in generation `N - 1`'s t-SNE
space are sampled first and become the pattern subsets for the next EMC stage.
The preferred `spb-clcc-array` workflow encodes these stages as Slurm arrays
with `afterok` dependencies, so the entire graph is submitted once and no
monitoring process is needed.

## File map

| File | Responsibility | May import GPU libraries at module import? |
| --- | --- | --- |
| `__init__.py` | Stable Pydantic/JobHelper payloads, pattern selection, detector radial selection | No |
| `_emc2d_run.py` | One GPU EMC reconstruction worker | Yes |
| `_loglikeli_run.py` | One GPU likelihood worker; emits per-pattern/model diagnostics | Yes |
| `likelihood_metadata.py` | Pure NumPy conversion of NeoEMC orientation results | No |
| `clcc.py` | Select best model rows, compute common-line features and t-SNE, write final outputs | Imports GPU CLCC only inside `main` |
| `workflow.py` | Prepare initial, likelihood, and next-generation files/manifests | No |
| `array_workflow.py` | Build the complete JobHelper array/dependency graph | No |
| `sequence.py` | Older resumable submit/wait coordinator | No |

New code should use `spb_pipeline.clcc_emc2d`. Modules under
`spb_pipeline.reconstruction.clcc_*` are compatibility shims for serialized
manifests created before the package move; do not add new logic there.

## Stable data contracts

- A frame is selected with a Parquet containing `frame_id`, or a table with
  `run` and run-local `emc_id`. `PatternSelection` normalizes these forms.
- `frame_id` is the stable beamtime identity. Do not substitute row position,
  chunk-local position, or `emc_id` for it.
- `LocalEMCHitIndices` reads patterns through `spb_pipeline.db`; do not load all
  EMC patterns eagerly or introduce a second database index.
- Bin 1 uses `PipelineConfig.detector_file`; bin 4 uses
  `PipelineConfig.reconstruction_detector_file`. Pattern binning and detector
  geometry must always match.
- Detector radii are in the configured detector file's native coordinate
  units. Both EMC and likelihood stages must receive identical radial cuts and
  `pixel_space="real"`.
- Validated model IDs are contiguous and zero based. `source_model_id` records
  the pre-validation ID.
- `loglikeli` is the marginal likelihood (log-sum-exp over sampled in-plane
  rotations), not the likelihood at the best rotation.
- `inplane_orientation_id` indexes `neoemc.inplane_quats(count)`. Its angle is
  `2*pi*id/count`, modulo `2*pi`, in NeoEMC's model-to-pattern convention. It is
  a discrete grid result, not continuous refinement.

The complete `max_loglikeli.parquet` schema, including orientation and model
assignment confidence fields, is documented under "Likelihood and CLCC" in
the beamtime operating document linked above.

## Output layout

```text
<config.reconstruction_dir>/clcc_emc2d/<label>/
├── selection.yaml
├── frame_id.parquet
├── chunks/chunk_*.parquet
├── dependency_jobs.yaml
└── iterNNNN/
    ├── jobs.yaml
    ├── patterns/*.parquet          # generation N > 0
    ├── models/*.parquet
    ├── models_validated/*.parquet
    ├── loglikeli_jobs.yaml
    ├── loglikeli/*.parquet
    ├── loglikeli/cl.h5
    └── max_loglikeli.parquet
```

Source code and generated reconstruction products are separate: never place
models, manifests, or likelihood output inside this package.

## Preferred usage

All commands assume the project root and `source source_this`.

Prepare generation zero from either a sample name or an explicit hit table:

```bash
uv run spb-clcc-prepare \
  --config configs/current.toml \
  --selected-hits /absolute/path/selected_hits.parquet \
  --label my_reconstruction \
  --datasets 32 --models-per-job 8 --iterations 80 \
  --minimum-detector-radius 40 --maximum-detector-radius 400 --bin 4
```

Build the complete dependency graph:

```bash
uv run spb-clcc-array my_reconstruction \
  --config configs/current.toml \
  --generations 3 --datasets 128 --patterns-per-dataset 8000 \
  --models-per-task 4 --reconstruction-iterations 80 \
  --minimum-detector-radius 40 --maximum-detector-radius 400 --bin 4
```

Inspect the generated YAML before submission, then submit it through
JobHelper:

```bash
manifest=/absolute/reconstruction/clcc_emc2d/my_reconstruction/dependency_jobs.yaml
uv run jh project from-config "$manifest" - run
uv run jh project from-config "$manifest" - run --nodry
```

The individual `spb-clcc-likelihood` and `spb-clcc-next` commands are useful
for recovery and investigation. `spb-clcc-run` is the legacy polling
coordinator; prefer the dependency graph for new work.

## Change and validation checklist

1. Keep scientific worker configuration in `EMC2DArgs` or `LogLikeliArgs` so
   it is serialized in JobHelper YAML; do not hide parameters in worker code.
2. Propagate a new parameter through initial preparation, later generations,
   array task construction, CLI parsing, and tests.
3. Preserve old Parquet schema readability when adding output columns.
4. Never overwrite an existing workflow or submit jobs as part of a unit test.
5. Run:

   ```bash
   source source_this
   uv run pytest -q tests/test_clcc.py \
     tests/test_clcc_detector_coordinates.py \
     tests/test_clcc_workflow.py \
     tests/test_clcc_array_workflow.py \
     tests/test_clcc_likelihood_metadata.py
   ```

GPU changes additionally require a small real-data Slurm validation because
the unit suite deliberately does not initialize CUDA or MPI.
