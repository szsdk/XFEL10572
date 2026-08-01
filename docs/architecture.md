# Pipeline architecture and maintenance notes

## Package boundaries

The repository is a staged data-analysis pipeline. Reusable logic belongs
under `src/spb_pipeline`; `apps` contains interactive or headless Marimo user
interfaces, and `analysis` contains beamtime investigations whose intermediate
steps are part of the scientific record.

```text
configuration
    └── VDS generation and pulse metadata
          └── metadata tables and sparse hit export
                └── EMC database and reconstruction
                      └── parametric fitting
                            └── statistical analysis and visualization
```

- `config.py` owns experiment paths, detector selection, and scheduler
  defaults. Reusable modules must receive a `PipelineConfig` or an explicit
  path rather than embed proposal paths.
- `runs.py` parses `rNNNN` identifiers only.
- `db` centralizes three distinct stores: typed run/sample metadata, lazy
  per-frame metadata scans, and the indexed sparse EMC collections. Only the
  `spb-run-db` importer reads the spreadsheet CSV; runtime code reads its
  normalized Parquet output with Polars. Their schemas and update order are
  documented in [`database.md`](database.md).
- `vds` creates virtual CXI files and attaches authoritative REDU hit flags and
  scheduled pump-laser state.
- `preprocessing` builds Parquet metadata, optional event diagnostics, and
  full-resolution/bin4 sparse EMC files.
- `reconstruction` provides the general detector transformations and NeoEMC
  tools. The global EMC index and random-access pattern API belong to `db`;
  `reconstruction.database` is only a compatibility shim.
- `clcc_emc2d` owns the complete iterative 2D EMC/CLCC domain: worker argument
  models, GPU kernels, likelihood aggregation, and JobHelper orchestration.
- `geometry` is independent of fitting and user interfaces. It owns reusable
  mesh/tetrahedron construction and topology caching.
- `fitting` adapts geometry to `mc_spi`, prepares MCMC chunks, and decodes
  result records.
- `analysis` contains reusable statistical joins and summaries. Plotting and
  interactive controls stay in `apps`.
- `workflows` composes stages without putting scheduler concerns into the
  scientific implementations.

## Established implementation conventions

- Use `uv` and keep `UV_CACHE_DIR` in proposal scratch space.
- Read proposal-specific paths through `PipelineConfig`. Applications honor
  `SPB_PIPELINE_CONFIG`, defaulting to `configs/current.toml`.
- Use `run_number_from_path` for run filenames and `spb_pipeline.db` for all
  run/sample, per-frame, and sparse EMC data access. Do not add another CSV
  parser or directly scan run metadata in feature modules.
- Use `job_array` and `write_manifest` for standard JobHelper CPU arrays.
  Manifest writes are atomic and retain a `.previous` copy when content
  changes.
- Large data products are written to a temporary sibling and installed with
  `os.replace`. Existing products must be inspected or require an explicit
  force/overwrite option.
- Stable frame identity is `(train_id << 12) | pulse_id`; `emc_id` is local to
  one run and follows the order of true REDU `is_hit` flags.
- `mc_spi` lengths are dimensionless coordinates. Conversion to physical nm
  requires both wavelength and detector Ewald radius; see
  `mcmc_bipyramid_fitting.md`.
- Keep scientific computation out of Marimo cells when it is shared by more
  than one application. `fitting.results` and `analysis.pump_probe` are the
  current examples.

## Deferred technical debt

These items were identified during the full code review but intentionally not
changed because they need scientific regression data or a compatibility
decision.

1. **GPU regression coverage.** NeoEMC, CLCC, and `mc_spi` execution are tested
   mostly through production runs. Small deterministic CUDA fixtures should be
   captured before restructuring their long orchestration functions.
2. **Beam calibration ownership.** The X-ray wavelength remains a fitting
   module constant while the Ewald radius comes from the configured detector.
   Moving wavelength into `PipelineConfig` is desirable for future beamtimes,
   but it changes serialized models and provenance and needs an explicit
   migration plan.
3. **CLCC compatibility layer.** The canonical package is now
   `spb_pipeline.clcc_emc2d`. Thin modules below `reconstruction` retain the old
   import paths so saved JobHelper payloads can still deserialize. Remove them
   only after auditing saved manifests. HTTP fetching is disabled; no
   credential is kept as a runtime default.
4. **Transactional output consistency.** Core VDS, metadata, EMC, database,
   detector, checkpoint, JSON-state, and standard manifest writes are atomic.
   Some fitting/CLCC preparation files are still direct writes because their
   multi-file overwrite and resume semantics need to be designed together.
5. **Application size.** The statistics notebooks are intentionally explicit
   scientific narratives, but some exceed 400 lines. Extract additional code
   only when it becomes shared; splitting cells solely to reduce line counts
   would make the analysis harder to review.
6. **Imported reference code style.** The detector-mask Jupytext notebook and
   low-level CLCC kernels preserve the structure of their beamtime references.
   Cosmetic rewrites should not be mixed with scientific changes.

## Validation expectations

For ordinary refactors, run:

```bash
source source_this
export UV_CACHE_DIR=/gpfs/exfel/u/scratch/SPB/202601/p010572/.uv-cache
uv run ruff check src tests apps
uv run pytest -q
uv run marimo check $(rg -l '^import marimo$' apps analysis --glob '*.py')
```

Changes to geometry, coordinate conversion, sparse EMC ordering, detector
binning, or GPU reconstruction additionally require comparison with a known
real-data output before submission.
