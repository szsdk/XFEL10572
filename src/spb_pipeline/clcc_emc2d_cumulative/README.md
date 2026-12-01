# Cumulative 2D EMC/CLCC

`spb_pipeline.clcc_emc2d_cumulative` is the corrected iterative CLCC workflow.
It shares the validated EMC and likelihood GPU workers with `clcc_emc2d`, but
keeps scientific state across generations.

Its two invariants are:

1. Every accepted model has a workflow-global ID stored in
   `<workdir>/model_registry/iterNNNN.parquet`.
2. Generation `N` compares its new likelihood rows with generation `N-1`'s
   cumulative `max_loglikeli.parquet`. Thus an older model remains the winner
   until a newer model produces a higher likelihood.

Reconstructed model IDs are allocated deterministically before submission.
Rejected models leave harmless gaps; CLCC uses an explicit model-ID-to-row
mapping and never assumes that an ID is an array index.

The dependency graph orders each generation as:

```text
prepare neighbourhoods -> reconstruct -> validate/register -> likelihood(new models)
    -> cumulative likelihood merge + CLCC(all registered models)
```

Prepare and build a graph with the `spb-clcc-cumulative-*` commands. Generated
products live below `<reconstruction_dir>/clcc_emc2d_cumulative/<label>` and
never modify products from the original pipeline.
