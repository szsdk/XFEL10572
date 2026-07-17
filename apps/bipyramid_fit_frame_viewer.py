import marimo

__generated_with = "0.23.14"
app = marimo.App(width="wide")

with app.setup(hide_code=True):
    from pathlib import Path

    import emcfile
    from geomft.visualize import gen_objs
    import marimo as mo
    import matplotlib.pyplot as plt
    import mc_spi
    from mc_spi._records_io import read_record_batch
    import numpy as np
    import polars as pl
    import trimesh

    from spb_pipeline.reconstruction.database import (
        BIN1_PIXELS,
        BIN4_PIXELS,
        EMCDatabase,
    )
    import yaml

    from spb_pipeline.fitting import MCMCJobArgs

    DEFAULT_WORKDIR = Path(
        "/gpfs/exfel/u/scratch/SPB/202601/p010572/fitting/"
        "au_bipyramids_selected_fivefold"
    )


@app.function(hide_code=True)
def flatten_structured(array: np.ndarray, prefix: str = "") -> dict[str, np.ndarray]:
    if array.dtype.names is None:
        if array.dtype.subdtype is not None:
            flat = array.reshape(len(array), -1)
            return {f"{prefix}{i}": flat[:, i] for i in range(flat.shape[1])}
        return {prefix.rstrip("_"): array}
    columns = {}
    for name in array.dtype.names:
        columns.update(flatten_structured(array[name], f"{prefix}{name}_"))
    return columns


@app.function(hide_code=True)
def fitted_pattern(model, detector):
    amplitude = np.asarray(
        mc_spi.transform_sample(detector, [model], backend="cpu")
    ).reshape(-1)
    return np.abs(amplitude) ** 2 * np.asarray(detector.factor)


@app.function(hide_code=True)
def dense_pattern(pattern):
    """Accept both emcfile dense arrays and scipy-style sparse patterns."""
    return np.asarray(
        pattern.todense() if hasattr(pattern, "todense") else pattern
    ).reshape(-1)


@app.function(hide_code=True)
def log_display(image, percentile=99.7):
    """Scale sparse rendered images from their positive pixels."""
    logged = np.log1p(np.clip(np.asarray(image, dtype=np.float64), 0, None))
    positive = logged[np.isfinite(logged) & (logged > 0)]
    vmax = float(np.percentile(positive, percentile)) if positive.size else 1.0
    return logged, max(vmax, np.finfo(np.float32).eps)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Five-fold bipyramid fit: frame viewer

    Inspect each observed bin-4 diffraction frame beside the pattern reconstructed
    from its best MCMC parameters. Select a completed fitting chunk, then move the
    frame slider. Stable acquisition identifiers and fitted dimensions are shown
    for every frame.
    """)
    return


@app.cell(hide_code=True)
def _():
    workdir_ui = mo.ui.text(
        value=str(DEFAULT_WORKDIR), label="fitting work directory", full_width=True
    )
    workdir_ui
    return (workdir_ui,)


@app.cell(hide_code=True)
def _(workdir_ui):
    workdir = Path(workdir_ui.value).expanduser().resolve()
    manifest_path = workdir / "jobs.yaml"
    mo.stop(
        not manifest_path.is_file(),
        mo.callout(f"Missing {manifest_path}", kind="danger"),
    )
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    completed = {
        name: payload
        for name, payload in manifest.get("jobs", {}).items()
        if Path(payload["config"]["output_fn"]).is_file()
    }
    mo.stop(
        not completed,
        mo.callout("No completed fitting result is available.", kind="warn"),
    )
    chunk_ui = mo.ui.dropdown(
        options=list(completed), value=next(iter(completed)), label="fitting chunk"
    )
    mo.hstack((chunk_ui, mo.md(f"**{len(completed)}** readable result file(s)")))
    return chunk_ui, manifest_path


@app.cell
def _(chunk_ui, manifest_path):
    args = MCMCJobArgs.from_config(f"{manifest_path}::jobs.{chunk_ui.value}.config")
    result = read_record_batch(str(args.output_fn))
    best_params = result.arrays["best_params"]
    metadata = pl.read_parquet(args.pattern.frame_id_fn)
    parameters = pl.DataFrame(flatten_structured(best_params)).with_columns(
        max_score=pl.Series(result.arrays["score_max"])
    )
    mo.stop(
        metadata.height != parameters.height,
        mo.callout(
            f"Chunk/result row mismatch: {metadata.height} vs {parameters.height}",
            kind="danger",
        ),
    )
    frame_table = pl.concat((metadata, parameters), how="horizontal_extend")
    detector = emcfile.detector(args.detector_fn)
    # detector.detd = detector.ewald_rad
    renderer = emcfile.det_render(detector)
    emc_index = pl.read_parquet(args.pattern.database_fn)
    num_pixels = {1: BIN1_PIXELS, 4: BIN4_PIXELS}[args.pattern.bin]
    emc_dir = Path(args.pattern.emc_dir)
    if args.pattern.bin == 4:
        emc_dir /= "bin4"
    pattern_database = EMCDatabase(emc_dir, num_pixels, emc_index)
    return args, best_params, detector, frame_table, pattern_database, renderer


@app.cell
def _(detector):
    detector.factor.mean()
    return


@app.cell
def _(detector):
    np.linalg.norm(detector.coor, axis=1).max()
    return


@app.cell(hide_code=True)
def _(frame_table):
    frame_ui = mo.ui.slider(
        0,
        frame_table.height - 1,
        value=0,
        step=1,
        debounce=True,
        show_value=True,
        full_width=True,
        label="frame within chunk",
    )
    frame_ui
    return (frame_ui,)


@app.cell(hide_code=True)
def _():
    # row = frame_table.row(frame_ui.value, named=True)
    # identity_names = [
    #     name
    #     for name in ("run", "train_id", "pulse_id", "frame_id", "hit_id", "emc_id")
    #     if name in row
    # ]
    # summary = {name: row[name] for name in identity_names}
    # summary.update(
    #     length_nm=model_length_to_nm(row["particle_obj_length"]),
    #     diameter_nm=model_length_to_nm(row["particle_obj_diameter"]),
    #     tip_diameter_nm=model_length_to_nm(row["particle_obj_tip_diameter"]),
    #     score=row["max_score"],
    # )
    # mo.ui.table(
    #     [{"quantity": key, "value": value} for key, value in summary.items()],
    #     selection=None,
    # )
    return


@app.cell(hide_code=True)
def _(
    args,
    best_params,
    detector,
    frame_table,
    frame_ui,
    pattern_database,
    renderer,
):
    index = frame_ui.value
    frame_selection = frame_table.slice(index, 1).select("frame_id")
    observed = dense_pattern(pattern_database.query(frame_selection)[0])
    fitted_model = args.mcmc_model.from_numpy(best_params[index])
    fitted = fitted_pattern(fitted_model, detector)
    _observed_image = renderer.render(observed)
    _fitted_image = renderer.render(fitted)

    def _percentile_vmax(image, percentile=99.3):
        _positive = np.asarray(image)
            # [np.asarray(image) > 0]
        if _positive.size == 0:
            return 1.0
        return  float(np.percentile(_positive, percentile))
        # return max(
        #     float(np.percentile(_positive, percentile)),
        #     float(np.finfo(np.float32).eps),
        # )

    _observed_vmax = _percentile_vmax(_observed_image)
    _fitted_vmax = _percentile_vmax(_fitted_image)

    _figure, _axes = plt.subplots(
        1, 2, figsize=(12, 5), sharey=True, constrained_layout=True
    )
    _axes[0].imshow(
        _observed_image,
        origin="lower",
        cmap="viridis",
        vmin=0,
        vmax=_observed_vmax,
        interpolation="none",
    )
    _axes[1].imshow(
        _fitted_image,
        origin="lower",
        cmap="viridis",
        vmin=0,
        vmax=_fitted_vmax,
    )
    _axes[0].set_title("observed photons")
    _axes[1].set_title("best-fit intensity")
    for _axis in _axes:
        _axis.set_facecolor("dimgray")
        _axis.set_xticks([])
        _axis.set_yticks([])
    _figure
    return (fitted_model,)


@app.cell(hide_code=True)
def _(fitted_model):
    fitted_scene = trimesh.Scene()
    fitted_scene.add_geometry(
        gen_objs(fitted_model.fourier_transform(), backend="trimesh")
    )
    mo.md("## Fitted 3D model")
    # fitted_scene.set_camera(
    #     angles=(0, 0, 0),
    #     distance=10,
    #     center=fitted_scene.centroid,
    #     fov=(1.0, 1.0),   # degrees
    # )
    fitted_scene.show()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
