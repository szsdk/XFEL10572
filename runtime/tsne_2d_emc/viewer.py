"""Inspect XFEL10572 models, pump states and acquisition conditions.

uv run marimo run runtime/tsne_2d_emc/viewer.py -- --workflow-root /results/reconstruction
"""

# Marimo displays bare expressions and preserves generated cell returns.
# ruff: noqa: B018, PLR1711

import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")

with app.setup(hide_code=True):
    import os
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    import h5py
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    from xfel10572.emc_source import RESULTS, SAMPLES
    from xfel10572.emc_viewer import (
        filter_hits,
        filter_options,
        model_pixels,
        read_frame,
    )


@app.function(hide_code=True)
def discover_generations(root: Path) -> list[Path]:
    """Discover generations with every required cumulative registry and output."""
    result = []
    for directory in sorted(Path(root).glob("iter[0-9][0-9][0-9][0-9]")):
        generation = int(directory.name[4:])
        registries = [
            Path(root) / "model_registry" / f"iter{i:04d}.parquet"
            for i in range(generation + 1)
        ]
        if (
            all(path.is_file() for path in registries)
            and (directory / "max_loglikeli.parquet").is_file()
            and (directory / "loglikeli" / "cl.h5").is_file()
        ):
            result.append(directory)
    return result


@app.function(hide_code=True)
def load_generation(root: Path, generation: int, *, include_images=True):
    """Return cumulative models, aligned model coordinates, and assignments."""
    if generation < 0:
        raise ValueError("Generation must be nonnegative")
    root = Path(root)
    directory = root / f"iter{generation:04d}"
    registries = [
        root / "model_registry" / f"iter{i:04d}.parquet" for i in range(generation + 1)
    ]
    required = [
        *registries,
        directory / "max_loglikeli.parquet",
        directory / "loglikeli" / "cl.h5",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing generation inputs: {missing}")
    columns = None if include_images else ["model_id", "generation"]
    models = pl.read_parquet(registries, columns=columns).sort("model_id")
    ids = models["model_id"]
    if (
        models.is_empty()
        or ids.null_count()
        or ids.n_unique() != models.height
        or not ids.dtype.is_integer()
        or ids.min() < 0
        or ids.max() > np.iinfo(np.uint32).max
    ):
        raise ValueError(
            "Registry model IDs must be unique nonnegative UInt32-compatible integers"
        )
    if (
        include_images and "model" not in models.columns
    ) or "generation" not in models.columns:
        raise ValueError("Registry requires model and generation columns")
    assignments = pl.read_parquet(directory / "max_loglikeli.parquet").sort("hit_id")
    for column in ("hit_id", "model_id"):
        values = assignments[column]
        if (
            values.null_count()
            or not values.dtype.is_integer()
            or (len(values) and values.min() < 0)
        ):
            raise ValueError(
                f"Assignment {column} must contain nonnull nonnegative integers"
            )
    if assignments["hit_id"].n_unique() != assignments.height:
        raise ValueError("Assignments must have unique hit_id values")
    unknown = assignments.select("model_id").join(
        models.select("model_id"), on="model_id", how="anti"
    )
    if unknown.height:
        raise ValueError("Assignments reference models outside the cumulative registry")
    with h5py.File(directory / "loglikeli" / "cl.h5") as result:
        coordinates = result["tsne"][:]
        if "hit_id" in result and not np.array_equal(
            result["hit_id"][:], assignments["hit_id"]
        ):
            raise ValueError("Embedding hit_id values do not match sorted assignments")
    if coordinates.shape != (models.height, 2):
        raise ValueError(
            "t-SNE shape does not match the sorted cumulative model registry"
        )
    return models, coordinates, assignments


@app.function(hide_code=True)
def join_metadata(assignments, metadata):
    """Add optional project metadata without losing or duplicating assignments."""
    if metadata is None:
        return assignments
    if "hit_id" not in metadata.columns:
        raise ValueError("Metadata requires the canonical hit_id column")
    ids = metadata["hit_id"]
    if ids.null_count() or ids.n_unique() != metadata.height:
        raise ValueError("Metadata hit_id values must be unique and nonnull")
    overlap = (set(assignments.columns) & set(metadata.columns)) - {"hit_id"}
    if overlap:
        raise ValueError(
            f"Metadata columns collide with assignments: {sorted(overlap)}"
        )
    missing = assignments.select("hit_id").join(
        metadata.select("hit_id"), on="hit_id", how="anti"
    )
    if missing.height:
        raise ValueError(f"Metadata is missing {missing.height} assigned hit IDs")
    return assignments.join(
        metadata, on="hit_id", how="left", validate="1:1", maintain_order="left"
    )


@app.function(hide_code=True)
def select_assignments(assignments, model_ids, coordinates, selection=None):
    """Select whole models by ROI; an empty ROI geometry means all models."""
    model_ids = np.asarray(model_ids)
    mask = np.ones(len(model_ids), dtype=bool)
    if selection:
        finite = np.isfinite(coordinates).all(axis=1)
        mask = np.zeros(len(model_ids), dtype=bool)
        mask[finite] = selection.get_mask(*coordinates[finite].T)
    selected_ids = model_ids[mask].tolist()
    rows = assignments.filter(pl.col("model_id").is_in(selected_ids)).sort("hit_id")
    return selected_ids, rows


@app.function(hide_code=True)
def export_assignments(rows, output: Path, id_column: str | None = None) -> Path:
    """Write assignment rows or renamed IDs to a new parquet file."""
    output = Path(output).expanduser().resolve()
    if not output.is_relative_to(Path("assets").resolve()):
        raise ValueError("Choose a path under the project assets directory")
    if output.suffix != ".parquet":
        raise ValueError("Choose an output filename ending in .parquet")
    if rows.is_empty():
        raise ValueError("No assignments to export")
    result = rows.sort("hit_id")
    if id_column is not None:
        if not id_column.strip():
            raise ValueError("The exported ID column name must not be empty")
        result = result.select(pl.col("hit_id").alias(id_column))
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete file. link() fails if another writer claimed the name.
    with NamedTemporaryFile(dir=output.parent) as stream:
        result.write_parquet(stream)
        stream.flush()
        os.link(stream.name, output)
    return output


@app.function(hide_code=True)
def load_metadata(root):
    return pl.read_parquet(root / "selection.parquet").rename({"frame_id": "hit_id"})


@app.function(hide_code=True)
def display_frame(frame, row: dict):
    """Display photon counts on the assembled, masked detector."""
    if frame is None:
        return mo.md("Measured frame preview is unavailable.")
    if isinstance(frame, bytes):
        return mo.image(frame)
    figure, axis = plt.subplots(figsize=(5, 5))
    axis.set_facecolor("dimgray")
    image = axis.imshow(
        np.log1p(frame), origin="lower", cmap="magma", interpolation="none"
    )
    figure.colorbar(image, ax=axis, label="log(1 + photons)")
    axis.set_title(f"Hit {row['hit_id']}")
    plt.close(figure)
    return figure


@app.cell(hide_code=True)
def _():
    pinned_root = mo.cli_args().get("workflow-root")
    results_root = mo.cli_args().get("results-root")
    _releases = {
        "Expanded reference": RESULTS / "expanded-r40-400",
        "v2 sample masks": RESULTS / "cleanup-v2-r40-400",
        "v2 sample masks · 388 frames excluded": RESULTS / "cleanup-v2-reject388-r40-400",
    }
    _available = {label: path for label, path in _releases.items() if path.is_dir()}
    release_picker = mo.ui.dropdown(
        _available or _releases,
        value=next(iter(_available or _releases)),
        label="Classification",
    )
    cohort_picker = mo.ui.dropdown(
        {name: key for key, name in SAMPLES.items()},
        value=SAMPLES["bp30"],
        label="Gold sample",
    )
    if pinned_root:
        _controls = [mo.md(f"Workflow `{pinned_root}`")]
    else:
        _release = mo.md(f"Classification `{results_root}`") if results_root else release_picker
        _controls = [_release, cohort_picker]
    mo.vstack([mo.md("# XFEL10572 · 2D EMC averages"), *_controls])
    return cohort_picker, pinned_root, release_picker, results_root


@app.cell(hide_code=True)
def _(cohort_picker, pinned_root, release_picker, results_root):
    workflow_root = (
        Path(pinned_root)
        if pinned_root
        else Path(results_root or release_picker.value) / cohort_picker.value
    )
    return (workflow_root,)


@app.cell(hide_code=True)
def _(workflow_root):
    metadata = load_metadata(workflow_root)
    return (metadata,)


@app.cell(hide_code=True)
def _(workflow_root):
    _generations = discover_generations(workflow_root)
    mo.stop(
        not _generations,
        mo.md(
            f"No viewable generations in `{workflow_root}`. Set the workflow path "
            "to the directory containing `model_registry/` and `iterNNNN/`."
        ),
    )
    generation_picker = mo.ui.dropdown(
        {path.name: int(path.name[4:]) for path in _generations},
        value=_generations[-1].name,
        label="Cumulative generation",
    )
    generation_picker
    return (generation_picker,)


@app.cell(hide_code=True)
def _(generation_picker, workflow_root):
    models, model_coordinates, raw_assignments = load_generation(
        workflow_root, generation_picker.value, include_images=False
    )
    model_ids = models["model_id"].to_numpy()
    iteration_dir = workflow_root / f"iter{generation_picker.value:04d}"
    return iteration_dir, model_coordinates, model_ids, models, raw_assignments


@app.cell(hide_code=True)
def _(metadata, raw_assignments):
    assignments_with_metadata = join_metadata(raw_assignments, metadata)
    return (assignments_with_metadata,)


@app.cell(hide_code=True)
def _(metadata):
    _fields = {
        "run": "Run",
        "pulse_id": "Pulse position",
        "pump_laser_on": "Pump on",
        "laser_fluence_mj_cm2": "Fluence (mJ/cm²)",
        "delay_ps": "Delay (ps)",
    }
    _extra = mo.cli_args().get("filter")
    if _extra and _extra not in _fields:
        _fields[_extra] = _extra
    filters = mo.ui.dictionary(
        {
            name: mo.ui.dropdown(
                filter_options(metadata[name]),
                value="All",
                label=label,
                searchable=True,
            )
            for name, label in _fields.items()
        }
    )
    filters.hstack(justify="start", wrap=True)
    return (filters,)


@app.cell(hide_code=True)
def _(assignments_with_metadata, filters):
    assignments = filter_hits(assignments_with_metadata, filters.value)
    return (assignments,)


@app.cell(hide_code=True)
def _(assignments, model_coordinates, models):
    _counts = (
        models.select("model_id")
        .join(
            assignments.group_by("model_id").len(),
            on="model_id",
            how="left",
            maintain_order="left",
        )["len"]
        .fill_null(0)
        .to_numpy()
    )
    _finite = np.isfinite(model_coordinates).all(axis=1)
    _figure, _axis = plt.subplots(figsize=(7, 5))
    _visible = _finite & (_counts > 0)
    if _visible.any():
        _histogram = _axis.hist2d(
            *model_coordinates[_visible].T,
            weights=_counts[_visible],
            bins=50,
            cmap="Blues",
        )
        _figure.colorbar(_histogram[3], ax=_axis, label="Assigned patterns")
    _axis.scatter(
        *model_coordinates[_finite].T, s=4, c="#233549", alpha=0.45, linewidths=0
    )
    _axis.set(
        title="Assignment density at model coordinates",
        xlabel="t-SNE 1",
        ylabel="t-SNE 2",
    )
    roi = mo.ui.matplotlib(_axis, debounce=True)
    plt.close(_figure)
    mo.vstack(
        [
            mo.md(
                f"**{assignments.height:,} filtered hits** · **{models.height:,} models** · "
                f"**{int((_counts == 0).sum()):,} without filtered hits** · "
                f"**{int((~_finite).sum()):,} without finite coordinates**\n\n"
                "Each hit inherits its winning model’s coordinates. Each cohort has independent axes. "
                "Draw a box or Shift-drag a lasso to select whole models and their filtered hits. "
                "Press Escape on the plot to include every model, including those without coordinates."
            ),
            roi,
        ]
    )
    return (roi,)


@app.cell(hide_code=True)
def _(assignments, model_coordinates, model_ids, roi):
    selected_model_ids, selected_rows = select_assignments(
        assignments, model_ids, model_coordinates, roi.value
    )
    mo.md(
        f"Selected **{len(selected_model_ids):,} models** and **{selected_rows.height:,} assignments**."
    )
    return selected_model_ids, selected_rows


@app.cell(hide_code=True)
def _(selected_model_ids):
    mo.stop(
        not selected_model_ids, mo.md("No models in this region. Clear or redraw it.")
    )
    model_picker = mo.ui.dropdown(
        {str(mid): mid for mid in selected_model_ids},
        value=str(selected_model_ids[0]),
        searchable=True,
        label="Global model ID",
    )
    image_power = mo.ui.slider(
        start=0.1,
        stop=1.0,
        step=0.1,
        value=0.2,
        debounce=True,
        show_value=True,
        label="Intensity power",
    )
    mo.hstack([model_picker, image_power], justify="start")
    return image_power, model_picker


@app.cell(hide_code=True)
def _(model_picker, models, workflow_root):
    _row = models.filter(pl.col("model_id") == model_picker.value)
    image_generation = int(_row["generation"][0])
    model_image = model_pixels(workflow_root, image_generation, model_picker.value)
    return image_generation, model_image


@app.cell(hide_code=True)
def _(image_power, model_picker, model_image, image_generation):
    _figure, _axis = plt.subplots(figsize=(5, 5))
    _plot = _axis.imshow(
        np.clip(model_image, 0, None) ** image_power.value,
        origin="lower",
        cmap="magma",
        interpolation="none",
    )
    _figure.colorbar(_plot, ax=_axis, label=f"Intensity ** {image_power.value:g}")
    _axis.set_title(f"Model {model_picker.value}, generation {image_generation}")
    plt.close(_figure)
    _figure
    return


@app.cell(hide_code=True)
def _(model_picker, selected_rows):
    model_hits = selected_rows.filter(pl.col("model_id") == model_picker.value)
    hit_table = mo.ui.table(
        model_hits,
        selection="single",
        page_size=8,
        show_column_summaries=False,
        show_download=False,
        label=f"Model {model_picker.value} · {len(model_hits):,} filtered winning hits",
    )
    mo.vstack(
        [
            hit_table,
            mo.md(
                "Select a row to inspect that frame, or inspect a random hit from this model. "
                "The likelihood gap compares candidates retained in the cumulative merge."
            ),
        ]
    )
    return hit_table, model_hits


@app.cell(hide_code=True)
def _(hit_table, model_hits):
    chosen_hits = hit_table.value if len(hit_table.value) else model_hits
    inspect_frame = mo.ui.run_button(
        label="Inspect measured frame", disabled=chosen_hits.is_empty()
    )
    inspect_frame
    return chosen_hits, inspect_frame


@app.cell(hide_code=True)
def _(chosen_hits, inspect_frame, workflow_root):
    mo.stop(not inspect_frame.value or chosen_hits.is_empty())
    frame_row = chosen_hits.sample(1).row(0, named=True)
    measured_frame = read_frame(frame_row, workflow_root)
    mo.vstack(
        [
            display_frame(measured_frame, frame_row),
            mo.ui.table(pl.DataFrame([frame_row]), selection=None, show_download=False),
        ]
    )
    return frame_row, measured_frame


@app.cell(hide_code=True)
def _(iteration_dir):
    export_path = mo.ui.text(
        value=str(
            Path("assets/results/tsne_2d_emc_viewer")
            / iteration_dir.parent.parent.name
            / iteration_dir.parent.name
            / iteration_dir.name
            / "selection.parquet"
        ),
        label="Export filtered ROI hits to",
        full_width=True,
    )
    export_mode = mo.ui.dropdown(
        ["Assignment rows", "IDs only"],
        value="Assignment rows",
        label="Export contents",
    )
    export_id_column = mo.ui.text(value="hit_id", label="ID-only column name")
    mo.vstack([export_path, export_mode, export_id_column])
    return export_id_column, export_mode, export_path


@app.cell(hide_code=True)
def _(export_id_column, export_mode, export_path, selected_rows):
    # Changing any export input recreates the button and clears a previous action.
    export_request = (
        Path(export_path.value),
        export_id_column.value if export_mode.value == "IDs only" else None,
    )
    save_selection = mo.ui.run_button(
        label="Export selection to a new file", disabled=selected_rows.is_empty()
    )
    save_selection
    return export_request, save_selection


@app.cell(hide_code=True)
def _(export_request, save_selection, selected_rows):
    mo.stop(not save_selection.value)
    try:
        _output = export_assignments(selected_rows, *export_request)
        _message = f"Saved `{_output}`"
    except (OSError, ValueError) as _error:
        _message = f"Export failed: {_error}"
    mo.md(_message)
    return


if __name__ == "__main__":
    app.run()
