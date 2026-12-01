# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.23.14",
#     "matplotlib==3.11.1",
#     "numpy==2.5.1",
#     "polars==1.43.0",
# ]
# ///
"""Interactive viewer for CLCC-guided 2D EMC reconstructions.

Run directly with ``uv run apps/clcc_reconstruction_viewer.py`` or open it in
the marimo editor. Paths come from ``configs/current.toml``.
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
    # WORKFLOW_LABEL = "au_bipyramids_30_100_det_v3_realspace"
    # WORKFLOW_LABEL = "au_bipyramids_30_100_gt1500_det_v3_r10_350_p5000_array"
    # WORKFLOW_LABEL = "au_bipyramids_selected_det_v2"
    # WORKFLOW_LABEL = "au_bipyramids_30_100_det_v3_r0_350_array"
    # WORKFLOW_LABEL = "au_bipyramids_30_100_gt1500_det_v3_bin1_r40_1400"
    # WORKFLOW_LABEL = "au_bipyramids_30_100_gt1500_det_v3_bin1_r40_700_p5000_array"
    # WORKFLOW_LABEL = "au_bipyramids_selected_hits_det_v3_bin1_r40_700_p5000_array"
    # WORKFLOW_LABEL = "au_bipyramids_30_100_gt1500_det_v3_bin4_r40_400_p5000_array"
    WORKFLOW_LABEL = 'au_bipyramids_30_100_gt1500_det_v3_bin4_r40_400_p8000_g5_array'
    # WORKFLOW_LABEL = 'au_bipyramids_30_100_full_det_v3_bin4_r40_400_p8000_g5_array'


@app.cell
def _():
    config = load_config(CONFIG_PATH)
    work_dir = config.reconstruction_dir / "clcc_emc2d" / WORKFLOW_LABEL
    complete_iterations = [
        path
        for path in sorted(work_dir.glob("iter[0-9][0-9][0-9][0-9]"))
        if list((path / "models").glob("*.parquet"))
        and (path / "loglikeli" / "cl.h5").is_file()
        and (path / "max_loglikeli.parquet").is_file()
    ]
    if not complete_iterations:
        raise FileNotFoundError(
            f"No complete CLCC iterations (models, cl.h5, assignments) in {work_dir}"
        )
    iteration_picker = mo.ui.dropdown(
        {path.name: path for path in complete_iterations},
        value=complete_iterations[-1].name,
        label="CLCC iteration",
    )
    mo.vstack(
        [
            mo.md("# CLCC 2D reconstruction viewer"),
            mo.md(f"Workflow: `{WORKFLOW_LABEL}`"),
            iteration_picker,
        ]
    )
    return config, iteration_picker


@app.cell
def _(assignments):
    assignments
    return


@app.cell
def _(iteration_picker):
    iteration_dir = iteration_picker.value
    model_dir = iteration_dir / "models_validated"
    if not model_dir.is_dir():
        model_dir = iteration_dir / "models"
    models = (
        pl.scan_parquet(sorted(model_dir.glob("*.parquet")))
        .collect()
        .sort("model_id")
    )
    model_ids = models["model_id"].to_list()
    model_tsne = ef.read_array(iteration_dir / "loglikeli" / "cl.h5::tsne")
    assignments = pl.read_parquet(iteration_dir / "max_loglikeli.parquet")
    if len(model_tsne) != len(model_ids):
        raise ValueError(
            f"t-SNE has {len(model_tsne)} models but model files have {len(model_ids)}"
        )
    return assignments, model_ids, model_tsne, models


@app.cell
def _(model_ids):
    model_picker = mo.ui.slider(
        steps=model_ids,
        value=model_ids[0],
        debounce=True,
        show_value=True,
        full_width=True,
        label="Model",
    )
    model_picker
    return (model_picker,)


@app.cell
def _(model_picker, models):
    model = models.filter(pl.col("model_id") == model_picker.value)["model"][0].to_numpy()
    fig, ax = plt.subplots()
    image = ax.imshow(
        model**0.2, vmin=0, vmax=1, origin="lower", extent=(-200, 200, -200, 200)
    )
    ax.set(xlim=(-100, 100), ylim=(-100, 100), title=f"Model {model_picker.value}")
    fig.colorbar(image, ax=ax)
    fig
    return


@app.cell
def _(model_tsne):
    _, ax_tsne = plt.subplots()
    ax_tsne.plot(model_tsne[:, 0], model_tsne[:, 1], ".", color="0.55")
    ax_tsne.set(
        title="Draw a selection on the model t-SNE map",
        xlabel="t-SNE 1",
        ylabel="t-SNE 2",
    )
    tsne_selection = mo.ui.matplotlib(ax_tsne, debounce=True)
    tsne_selection
    return (tsne_selection,)


@app.cell(hide_code=True)
def _(model_ids, model_tsne, tsne_selection):
    mask = tsne_selection.value.get_mask(model_tsne[:, 0], model_tsne[:, 1])
    selected_model_ids = np.asarray(model_ids)[mask].tolist()
    if not selected_model_ids:
        selected_model_ids = model_ids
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
    selected_model = models.filter(
        pl.col("model_id") == selected_model_picker.value
    )["model"][0].to_numpy()
    fig_selected, ax_selected = plt.subplots()
    ax_selected.imshow(selected_model**0.2, vmax=1.8, vmin=0.2, origin="lower")
    ax_selected.set_title(f"Selected model {selected_model_picker.value}")
    fig_selected
    return


@app.cell
def _(assignments, selected_model_ids):
    frames_in_models = assignments.filter(pl.col("model_id").is_in(selected_model_ids))
    random_frame = mo.ui.run_button(
        label=f"Show random assigned frame ({frames_in_models.height:,} available)"
    )
    random_frame
    return frames_in_models, random_frame


@app.cell(hide_code=True)
def _(config, frames_in_models, random_frame):
    random_frame
    if frames_in_models.is_empty():
        mo.stop(True, mo.md("No diffraction frames are assigned to this selection."))

    frame = frames_in_models.sample(1)
    frame_id = frame["hit_id"][0]
    query = pl.DataFrame({"frame_id": [frame_id]}, schema={"frame_id": pl.UInt64})
    _, bin1_db, _ = open_databases(config)
    pattern = bin1_db.query(query)[0]

    detector = ef.detector(config.detector_file)
    detector.detd = detector.ewald_rad
    renderer = ef.det_render(detector)
    fig_frame, ax_frame = plt.subplots()
    ax_frame.imshow(
        renderer.render(pattern),
        vmax=4,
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


if __name__ == "__main__":
    app.run()
