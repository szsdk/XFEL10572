# CLCC 2D agent guidance

Read `README.md` in this directory and `docs/clcc_reconstruction.md` before
changing this package.

- This directory is the canonical implementation. Files under
  `spb_pipeline.reconstruction.clcc_*` are compatibility-only shims.
- Preserve old JobHelper dotted paths and old likelihood Parquet readability.
- Keep binning, detector geometry, pixel-space convention, and radial cutoffs
  identical across reconstruction and likelihood stages.
- Keep `frame_id` stable across chunks and iterations. Never infer identity
  from a row number.
- Put every scientific or scheduling parameter into serialized job arguments
  and propagate it through every generation.
- Treat `loglikeli` as orientation-marginalized. The best sampled orientation
  and its likelihood are separate fields.
- Prefer the JobHelper array/dependency workflow. Do not introduce a new
  polling coordinator.
- Do not alter generated reconstruction products or submit Slurm jobs unless
  the user explicitly requests it.
- Run the CLCC tests after ordinary changes; require a real GPU Slurm smoke
  test after CUDA or NeoEMC worker changes.
