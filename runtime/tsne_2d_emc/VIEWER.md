# XFEL10572 reconstruction viewer

From the checkout root, launch the notebook in the project uv environment. The default opens the 30–100 Au bipyramids at generation 4.

```bash
source runtime/tsne_2d_emc/env.sh
UV_PROJECT_ENVIRONMENT="$(realpath .venv)" uv run --no-sync marimo run runtime/tsne_2d_emc/viewer.py
```

The sample selector reads `bp20`, `bp30`, `rods` and `spheres` under `assets/results/tsne_2d_emc/expanded-r40-400/`. Select an iteration from `iter0000` through `iter0004`. For a downloaded cohort, extract its generation archives together under `assets/` and append `-- --workflow-root assets/<cohort>` to the launch command. Extract the viewer source bundle into the CNI-142 checkout or over the CNI-137 final workflow bundle, which provides the project environment and `xfel10572.emc_source`. A CPU host can browse all saved results.

- Filter hits by run, pump state, fluence and delay together. **All** includes missing values and **Unknown** selects them. Counts and density reflect the active filters.
- Each point is a registered average. Each hit inherits its winning model’s coordinates. The background sums hits in spatial bins. Axes are specific to the cohort and generation. Drag a box or Shift-drag a lasso. Press Escape with the plot focused to restore every model and its filtered hits. Models without finite coordinates remain available with the region cleared.
- Search **Global model ID** within the selection. The image title gives the generation that introduced that average. The table shows its filtered occupancy and winning hits, including canonical IDs, likelihoods, runner-up diagnostics and acquisition conditions. A zero-hit model still has an image and an empty table. The likelihood gap compares candidates retained in the cumulative merge.
- Select a hit row and click **Inspect measured frame** to read that hit, or click with no row selected for a random hit of the displayed model. This needs `emc/bin4/rNNNN.emc` for its run and `geom/det_260626_v3_bin4.h5` under the p010572 beamtime root. Expanded previews use good pixels at native radius 40–400. The selection table maps canonical `frame_id` to `hit_id` and supplies the run-local `emc_id`.
- **Export selection to a new file** saves all filtered hits in the region, across its models. The assignment Parquet preserves the join and likelihood diagnostics. IDs-only writes sorted canonical hit IDs with the chosen column name. Choose a new filename under `assets/` for each export.

For archive-only browsing, each cohort needs `selection.parquet`, the `model_registry/iterNNNN.parquet` files through the chosen generation, and that generation’s `max_loglikeli.parquet` and `loglikeli/cl.h5`. The notebook reads cumulative ID and generation columns and fetches the displayed image from its original registry on demand.

To repeat the checks on the full expanded dataset, run these from the same checkout after sourcing the environment.

```bash
UV_PROJECT_ENVIRONMENT="$(realpath .venv)" uv run --no-sync marimo check runtime/tsne_2d_emc/viewer.py
MPLBACKEND=Agg .venv/bin/python runtime/tsne_2d_emc/check_viewer.py
```
