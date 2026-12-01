"""Inspect XFEL10572 models, pump states and acquisition conditions.

uv run marimo run runtime/tsne_2d_emc/viewer.py -- --workflow-root /results/reconstruction
"""

# Marimo displays bare expressions and preserves generated cell returns.
# ruff: noqa: B018, PLR1711

import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")

with app.setup(hide_code=True):
    from pathlib import Path

    import emcfile as ef
    import h5py
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl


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
    if (include_images and "model" not in models.columns) or "generation" not in models.columns:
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
        if "hit_id" in result and not np.array_equal(result["hit_id"][:], assignments["hit_id"]):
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
    output = Path(output).expanduser()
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
    with output.open("xb") as stream:
        result.write_parquet(stream)
    return output


@app.function(hide_code=True)
def load_metadata(root):
    return pl.read_parquet(root / "selection.parquet").rename({"frame_id": "hit_id"})


@app.function(hide_code=True)
def read_frame(row: dict):
    from xfel10572.emc_source import BEAM, GEOMETRY

    if not GEOMETRY.is_file():
        return None
    det = ef.detector(GEOMETRY)
    inner, outer = (40, 400) if "photons_40_400" in row else (0, 350)
    radius = np.linalg.norm(det.coor, axis=1)
    keep = (det.mask == 0) & (radius >= inner) & (radius <= outer)
    image = ef.file_patterns(BEAM / f"emc/bin4/r{row['run']:04d}.emc")[row["emc_id"]]
    return ef.detector_renderer(det[keep]).render(image[keep])


@app.function(hide_code=True)
def display_frame(frame, row: dict):
    """Display photon counts on the assembled, masked detector."""
    if frame is None:
        return mo.md("Measured frame preview is unavailable.")
    if isinstance(frame, bytes):
        return mo.image(frame)
    figure, axis = plt.subplots(figsize=(5, 5))
    axis.set_facecolor("dimgray")
    image = axis.imshow(np.log1p(frame), origin="lower", cmap="magma", interpolation="none")
    figure.colorbar(image, ax=axis, label="log(1 + photons)")
    axis.set_title(f"Hit {row['hit_id']}")
    plt.close(figure)
    return figure


@app.cell(hide_code=True)
def _():
    workflow_root = Path(mo.cli_args().get("workflow-root") or "assets/results/tsne_2d_emc/bp30/job-26066236")
    return (workflow_root,)


@app.cell(hide_code=True)
def _(workflow_root):
    metadata = load_metadata(workflow_root)
    filter_column = mo.cli_args().get("filter") or "pump_laser_on"
    return filter_column, metadata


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
    mo.vstack([mo.md("# EMCClassify reconstruction viewer"), generation_picker])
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
def _(filter_column, metadata, raw_assignments):
    assignments_with_metadata = join_metadata(raw_assignments, metadata)
    if (
        filter_column is not None
        and filter_column not in assignments_with_metadata.columns
    ):
        raise ValueError(f"Unknown metadata filter column: {filter_column}")
    _values = (
        []
        if filter_column is None
        else assignments_with_metadata[filter_column]
        .drop_nulls()
        .unique()
        .sort()
        .to_list()
    )
    metadata_picker = mo.ui.dropdown(
        {"All assignments": None, **{repr(value): value for value in _values}},
        value="All assignments",
        label=filter_column or "Assignments",
    )
    metadata_picker
    return assignments_with_metadata, metadata_picker


@app.cell(hide_code=True)
def _(assignments_with_metadata, filter_column, metadata_picker):
    assignments = assignments_with_metadata
    if filter_column is not None and metadata_picker.value is not None:
        assignments = assignments.filter(pl.col(filter_column) == metadata_picker.value)
    return (assignments,)


@app.cell(hide_code=True)
def _(assignments, model_coordinates, models):
    _summary = (
        models.select("model_id", "generation")
        .join(
            assignments.group_by("model_id").len(),
            on="model_id",
            how="left",
            maintain_order="left",
            validate="1:1",
        )
        .with_columns(pl.col("len").fill_null(0))
        .group_by("generation")
        .agg(
            pl.len().alias("registered_models"),
            pl.col("len").sum().alias("assigned_patterns"),
        )
        .sort("generation")
    )
    _unembedded = int((~np.isfinite(model_coordinates).all(axis=1)).sum())
    mo.vstack(
        [
            mo.md(
                f"**{assignments.height:,} assignments**, **{models.height:,} cumulative models**. "
                f"{_unembedded:,} models have no finite t-SNE coordinates."
            ),
            mo.ui.table(_summary, selection=None),
        ]
    )
    return


@app.cell(hide_code=True)
def _(assignments, model_coordinates, model_ids):
    _counts = (
        pl.DataFrame({"model_id": model_ids})
        .join(
            assignments.group_by("model_id").len(),
            on="model_id",
            how="left",
            maintain_order="left",
            validate="1:1",
        )
        .with_columns(pl.col("len").fill_null(0))
    )["len"].to_numpy()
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
    _axis.scatter(*model_coordinates[_finite].T, s=8, c="gray", alpha=0.5)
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
                "Draw a box or Shift-drag a lasso to select models and their assignments. "
                "Clear the region to include every model, including those without coordinates."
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
    model_picker = mo.ui.slider(
        steps=selected_model_ids,
        value=selected_model_ids[0],
        debounce=True,
        show_value=True,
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
    mo.vstack([model_picker, image_power])
    return image_power, model_picker


@app.cell(hide_code=True)
def _(model_picker, models, workflow_root):
    _row = models.filter(pl.col("model_id") == model_picker.value)
    image_generation = int(_row["generation"][0])
    _registry = workflow_root / "model_registry" / f"iter{image_generation:04d}.parquet"
    model_image = (pl.scan_parquet(_registry).filter(pl.col.model_id == model_picker.value)
                   .select("model").collect()["model"][0].to_numpy())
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
def _(selected_rows):
    inspect_frame = mo.ui.run_button(
        label="Inspect a random selected assignment", disabled=selected_rows.is_empty()
    )
    inspect_frame
    return (inspect_frame,)


@app.cell(hide_code=True)
def _(inspect_frame, selected_rows):
    mo.stop(not inspect_frame.value)
    frame_row = selected_rows.sample(1).row(0, named=True)
    measured_frame = read_frame(frame_row)
    mo.vstack(
        [
            display_frame(measured_frame, frame_row),
            mo.ui.table(pl.DataFrame([frame_row]), selection=None),
        ]
    )
    return frame_row, measured_frame


@app.cell(hide_code=True)
def _(iteration_dir):
    export_path = mo.ui.text(
        value=str(iteration_dir / "viewer_selection.parquet"),
        label="Export path",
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
