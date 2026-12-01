# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.23.14",
#     "matplotlib==3.11.1",
#     "numpy==2.5.1",
#     "polars==1.43.0",
# ]
# ///
"""Interactive viewer for cumulative CLCC-guided 2D EMC reconstructions.

Run with ``uv run apps/clcc_cumulative_reconstruction_viewer.py`` or open the
file in the marimo editor.  Unlike ``clcc_reconstruction_viewer.py``, this
viewer reads the workflow-wide model registry, so a selected model may come
from any completed generation.
"""

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")

with app.setup:
    from pathlib import Path

    import emcfile as ef
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    from spb_pipeline.config import load_config
    from spb_pipeline.db import open_databases

    CONFIG_PATH = Path(__file__).parents[1] / "configs" / "current.toml"
    WORKFLOW_LABEL = (
        # "au_bipyramids_30_100_full_det_v3_bin4_r80_400_p8000_g5_array"
        "au_bipyramids_30_100_pumped_full_det_v3_bin4_r80_400_p8000_g5_array"
        # "au_bipyramids_30_100_unpumped_full_det_v3_bin4_r80_400_p8000_g5_array"
        # "au_bipyramids_30_100_full_det_v3_bin4_r40_400_p8000_g5_array"
        # "au_bipyramids_30_100_pumped_full_det_v3_bin4_r40_400_8000_g5_array"
        # "au_bipyramids_30_100_unpumped_full_det_v3_bin4_r40_400_p8000_g5_array"
    )


@app.cell
def _():
    config = load_config(CONFIG_PATH)
    work_dir = (
        config.reconstruction_dir / "clcc_emc2d_cumulative" / WORKFLOW_LABEL
    )
    registry_dir = work_dir / "model_registry"
    complete_iterations = [
        path
        for path in sorted(work_dir.glob("iter[0-9][0-9][0-9][0-9]"))
        if (registry_dir / f"{path.name}.parquet").is_file()
        and (path / "loglikeli" / "cl.h5").is_file()
        and (path / "max_loglikeli.parquet").is_file()
    ]
    if not complete_iterations:
        raise FileNotFoundError(
            "No complete cumulative CLCC iterations "
            f"(registry, cl.h5, assignments) in {work_dir}"
        )
    iteration_picker = mo.ui.dropdown(
        {path.name: path for path in complete_iterations},
        value=complete_iterations[-1].name,
        label="Cumulative CLCC iteration",
    )
    mo.vstack(
        [
            mo.md("# Cumulative CLCC 2D reconstruction viewer"),
            mo.md(f"Workflow: `{WORKFLOW_LABEL}`"),
            mo.md(
                "Each iteration retains its previous best pattern assignments and "
                "adds only the newly reconstructed models to the candidate set."
            ),
            iteration_picker,
        ]
    )
    return config, iteration_picker, registry_dir, work_dir


@app.cell
def _(iteration_picker, registry_dir):
    iteration_dir = iteration_picker.value
    iteration_number = int(iteration_dir.name.removeprefix("iter"))
    registry_paths = [
        registry_dir / f"iter{generation:04d}.parquet"
        for generation in range(iteration_number + 1)
    ]
    missing = [path for path in registry_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing cumulative registry files: {missing}"
        )

    model_tsne = ef.read_array(iteration_dir / "loglikeli" / "cl.h5::tsne")
    registry_model_ids = ef.read_array(
        iteration_dir / "loglikeli" / "cl.h5::registry_model_id"
    )
    model_generation = ef.read_array(
        iteration_dir / "loglikeli" / "cl.h5::model_generation"
    )
    models = pl.read_parquet(registry_paths).sort("model_id")
    model_ids = models["model_id"].to_numpy()
    if not np.array_equal(model_ids, registry_model_ids):
        raise ValueError(
            "The model registry does not match registry_model_id in cl.h5; "
            "do not view a partially overwritten iteration."
        )
    if len(model_tsne) != len(model_ids) or len(model_generation) != len(
        model_ids
    ):
        raise ValueError(
            "The cumulative embedding length does not match its registry"
        )
    assignments = pl.read_parquet(iteration_dir / "max_loglikeli.parquet")
    return assignments, model_generation, model_ids, model_tsne, models


@app.cell(hide_code=True)
def _(assignments, model_generation, model_ids):
    generation_summary = (
        pl.DataFrame({"model_id": model_ids, "generation": model_generation})
        .join(
            assignments.group_by("model_id")
            .len()
            .rename({"len": "assigned_patterns"}),
            on="model_id",
            how="left",
        )
        .with_columns(pl.col("assigned_patterns").fill_null(0))
        .group_by("generation")
        .agg(
            pl.len().alias("registered_models"),
            pl.col("assigned_patterns").sum(),
        )
        .sort("generation")
    )
    mo.vstack(
        [
            mo.md(
                f"**{assignments.height:,} patterns** are assigned across "
                f"**{len(model_ids):,} cumulative models**."
            ),
            generation_summary,
        ]
    )
    return


@app.cell
def _(model_ids):
    model_picker = mo.ui.slider(
        steps=model_ids,
        value=model_ids[0],
        debounce=True,
        show_value=True,
        full_width=True,
        label="Global model ID",
    )
    model_picker
    return (model_picker,)


@app.cell
def _(model_picker, models):
    _selected = models.filter(pl.col("model_id") == model_picker.value)
    _model = _selected["model"][0].to_numpy()
    _generation = _selected["generation"][0]
    fig, ax = plt.subplots()
    image = ax.imshow(
        _model**0.2,
        vmin=0,
        vmax=1,
        origin="lower",
        extent=(-200, 200, -200, 200),
    )
    ax.set(
        xlim=(-100, 100),
        ylim=(-100, 100),
        title=f"Model {model_picker.value} (generation {_generation})",
    )
    fig.colorbar(image, ax=ax)
    fig
    return


@app.cell
def _(model_generation, model_tsne):
    _, ax_tsne = plt.subplots()
    scatter = ax_tsne.scatter(
        model_tsne[:, 0],
        model_tsne[:, 1],
        c=model_generation,
        cmap="viridis",
        s=12,
        alpha=0.75,
    )
    ax_tsne.set(
        title="Cumulative model t-SNE: draw a selection",
        xlabel="t-SNE 1",
        ylabel="t-SNE 2",
    )
    ax_tsne.figure.colorbar(scatter, ax=ax_tsne, label="model generation")
    tsne_selection = mo.ui.matplotlib(ax_tsne, debounce=True)
    tsne_selection
    return (tsne_selection,)


@app.cell(hide_code=True)
def _(model_ids, model_tsne, tsne_selection):
    finite = np.isfinite(model_tsne).all(axis=1)
    mask = finite & tsne_selection.value.get_mask(
        model_tsne[:, 0], model_tsne[:, 1]
    )
    selected_model_ids = np.asarray(model_ids)[mask].tolist()
    if not selected_model_ids:
        selected_model_ids = np.asarray(model_ids)[finite].tolist()
    if not selected_model_ids:
        mo.stop(True, mo.md("No models have a finite t-SNE position."))
    selected_model_picker = mo.ui.slider(
        steps=selected_model_ids,
        value=selected_model_ids[0],
        debounce=True,
        show_value=True,
        full_width=True,
        label="Model in t-SNE selection",
    )
    selected_model_picker
    return selected_model_ids, selected_model_picker


@app.cell(hide_code=True)
def _(models, selected_model_picker):
    _selected = models.filter(
        pl.col("model_id") == selected_model_picker.value
    )
    _model = _selected["model"][0].to_numpy()
    _generation = _selected["generation"][0]
    fig_selected, ax_selected = plt.subplots()
    ax_selected.imshow(_model**0.2, vmax=1.1, vmin=0.2, origin="lower")
    ax_selected.set_title(
        f"Selected model {selected_model_picker.value} (generation {_generation})"
    )
    fig_selected
    return


@app.cell
def _(assignments, selected_model_ids):
    frames_in_models = assignments.filter(
        pl.col("model_id").is_in(selected_model_ids)
    )
    random_frame = mo.ui.run_button(
        label=f"Show random assigned frame ({frames_in_models.height:,} available)"
    )
    random_frame
    return frames_in_models, random_frame


@app.cell
def _():
    WORKFLOW_LABEL
    return


@app.cell
def _():
    from datetime import datetime

    return (datetime,)


@app.cell
def _(datetime):
    datetime.now().strftime("%Y%m%d_%H%M%S")
    return


@app.cell
def _():
    save_frames = mo.ui.run_button(label="save frames")
    save_frames
    return (save_frames,)


@app.cell
def _(frames_in_models, save_frames, work_dir):
    if save_frames.value:
        _fn = work_dir / "pattern_{}.parquet".format(len(frames_in_models))
        frames_in_models.write_parquet(_fn)
        print(_fn)
    return


@app.cell(hide_code=True)
def _(config, frames_in_models, random_frame):
    random_frame
    if frames_in_models.is_empty():
        mo.stop(
            True,
            mo.md("No diffraction frames are assigned to this selection."),
        )

    frame = frames_in_models.sample(1)
    frame_id = frame["hit_id"][0]
    query = pl.DataFrame(
        {"frame_id": [frame_id]}, schema={"frame_id": pl.UInt64}
    )
    _, bin1_db, _ = open_databases(config)
    pattern = bin1_db.query(query)[0]

    detector = ef.detector(config.detector_file)
    detector.detd = detector.ewald_rad
    renderer = ef.det_render(detector)
    fig_frame, ax_frame = plt.subplots()
    ax_frame.imshow(
        renderer.render(pattern),
        vmax=3,
        origin="lower",
        extent=renderer.frame_extent(),
    )
    ax_frame.set(
        xlim=(-250, 250),
        ylim=(-250, 250),
        facecolor="dimgray",
        title=f"Frame {frame_id}",
    )
    mo.vstack([fig_frame, frame.with_columns(pl.col("hit_id").cast(str))])
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
