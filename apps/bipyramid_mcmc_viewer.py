import marimo

__generated_with = "0.23.14"
app = marimo.App(width="wide")

with app.setup(hide_code=True):
    from pathlib import Path

    import emcfile
    import marimo as mo
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import mc_spi
    from mc_spi._records_io import read_record_batch
    import numpy as np
    import polars as pl
    import yaml

    from spb_pipeline.fitting import (
        FiveFoldBipyramid,
        MCMCJobArgs,
        model_length_to_nm,
        nm_to_model_length,
    )

    DEFAULT_WORKDIR = Path(
        "/gpfs/exfel/u/scratch/SPB/202601/p010572/fitting/"
        "au_bipyramids_selected_fivefold"
    )


@app.function(hide_code=True)
def flatten_structured(array: np.ndarray, prefix: str = "") -> dict[str, np.ndarray]:
    if array.dtype.names is None:
        if array.dtype.subdtype is not None:
            flat = array.reshape(len(array), -1)
            return {f"{prefix}{idx}": flat[:, idx] for idx in range(flat.shape[1])}
        return {prefix.rstrip("_"): array}
    columns: dict[str, np.ndarray] = {}
    for name in array.dtype.names:
        columns.update(flatten_structured(array[name], f"{prefix}{name}_"))
    return columns


@app.function(hide_code=True)
def model_figure(model: FiveFoldBipyramid):
    vertices, face_ids = model.vertices_and_faces()
    vertices_nm = vertices * model_length_to_nm(1.0)
    faces = [vertices_nm[list(face)] for face in face_ids]
    figure = plt.figure(figsize=(7, 6))
    axis = figure.add_subplot(111, projection="3d")
    collection = Poly3DCollection(
        faces, facecolor="#d4a72c", edgecolor="#4c3a00", alpha=0.82, linewidth=0.9
    )
    axis.add_collection3d(collection)
    limit = model_length_to_nm(max(model.length, model.diameter)) * 0.58
    axis.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
    axis.set_box_aspect((1, 1, 1))
    axis.set_xlabel("x (nm)")
    axis.set_ylabel("long axis y (nm)")
    axis.set_zlabel("z (nm)")
    axis.set_title("Five-fold flat-tip bipyramid")
    return figure


@app.function(hide_code=True)
def normalize_pattern(raw: np.ndarray, good: np.ndarray) -> np.ndarray:
    normalized = raw.astype(np.float32, copy=True)
    total = float(normalized[good].sum())
    if total > 0:
        normalized[good] *= good.sum() / total
    return normalized


@app.function(hide_code=True)
def reconstructed_pattern(initial_model, best_params, frame_index, detector, good):
    model = initial_model.from_numpy(best_params[frame_index])
    detector_good = detector[good]
    amplitude = np.asarray(
        mc_spi.transform_sample(detector_good, [model], backend="cpu")
    ).reshape(-1)
    intensity = np.abs(amplitude) ** 2 * np.asarray(detector_good.factor)
    raw = np.zeros(detector.num_pix, dtype=np.float32)
    raw[good] = intensity
    return raw


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Five-fold Au bipyramid MCMC fitting

    The model is a pentagonal bipyramid truncated by two **flat pentagonal
    tips**. It is evaluated as 30 exact tetrahedral Fourier transforms, so
    the fit does not depend on a voxel grid. Dimensions below are in nm.
    Internally, `mc_spi` stores the dimensionless coordinate
    `length_nm / (wavelength_nm * ewald_radius)`, not µm.
    """)
    return


@app.cell(hide_code=True)
def _():
    length_nm = mo.ui.slider(70, 130, value=100, step=1, label="length (nm)")
    diameter_nm = mo.ui.slider(20, 45, value=30, step=1, label="diameter (nm)")
    tip_nm = mo.ui.slider(1, 12, value=6, step=1, label="flat-tip diameter (nm)")
    mo.hstack((length_nm, diameter_nm, tip_nm), widths="equal")
    return diameter_nm, length_nm, tip_nm


@app.cell
def _(diameter_nm, length_nm, tip_nm):
    preview_model = FiveFoldBipyramid(
        length=nm_to_model_length(length_nm.value),
        diameter=nm_to_model_length(diameter_nm.value),
        tip_diameter=nm_to_model_length(tip_nm.value),
        density=1.0,
    )
    mo.hstack(
        (
            model_figure(preview_model),
            mo.md(
                f"""
                **Current geometry**

                - five-fold rotational symmetry
                - length: {length_nm.value} nm
                - equatorial diameter: {diameter_nm.value} nm
                - flat-tip diameter: {tip_nm.value} nm
                - volume: {preview_model.volume() * model_length_to_nm(1.0) ** 3:.1f} nm³
                """
            ),
        ),
        widths=(3, 2),
    )
    return


@app.cell(hide_code=True)
def _():
    workdir = mo.ui.text(
        value=str(DEFAULT_WORKDIR), label="fitting work directory", full_width=True
    )
    workdir
    return (workdir,)


@app.cell(hide_code=True)
def _(workdir):
    manifest_path = Path(workdir.value) / "jobs.yaml"
    manifest_data = (
        yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"jobs": {}}
    )
    job_names = list(manifest_data.get("jobs", {}))
    job = mo.ui.dropdown(
        options=job_names,
        value=job_names[0] if job_names else None,
        label="completed chunk",
        searchable=True,
    )
    mo.vstack(
        (
            job,
            mo.md(
                f"Manifest: `{manifest_path}`  \n"
                f"Configured chunks: **{len(job_names)}**"
            ),
        )
    )
    return job, manifest_path


@app.cell
def _(job, manifest_path):
    mo.stop(
        job.value is None,
        mo.callout("No JobHelper manifest is available yet.", kind="warn"),
    )
    fitting_args = MCMCJobArgs.from_config(f"{manifest_path}::jobs.{job.value}.config")
    result_path = Path(fitting_args.output_fn)
    mo.stop(
        not result_path.is_file(),
        mo.callout(f"This chunk has no result yet: {result_path}", kind="warn"),
    )
    result = read_record_batch(str(result_path))
    best_params = result.arrays["best_params"]
    result_frame = pl.DataFrame(flatten_structured(best_params)).with_columns(
        max_score=pl.Series(result.arrays["score_max"])
    )
    detector = emcfile.detector(fitting_args.detector_fn)
    good = detector.mask == emcfile.PixelType.GOOD
    patterns = fitting_args.pattern.data()
    renderer = emcfile.det_render(detector)
    return (
        best_params,
        detector,
        fitting_args,
        good,
        patterns,
        renderer,
        result_frame,
    )


@app.cell(hide_code=True)
def _(result_frame):
    frame_index = mo.ui.slider(
        0,
        result_frame.height - 1,
        value=0,
        step=1,
        label="frame within chunk",
        show_value=True,
        debounce=True,
    )
    frame_index
    return (frame_index,)


@app.cell
def _(frame_index, result_frame):
    fitted_row = result_frame.row(frame_index.value, named=True)
    mo.ui.table(
        [{"parameter": key, "value": value} for key, value in fitted_row.items()]
    )
    return


@app.cell
def _(frame_index, result_frame):
    length_column = "particle_obj_length"
    diameter_column = "particle_obj_diameter"
    overview, _overview_axis = plt.subplots(figsize=(7, 5))
    artist = _overview_axis.scatter(
        result_frame[length_column] * model_length_to_nm(1.0),
        result_frame[diameter_column] * model_length_to_nm(1.0),
        c=result_frame["max_score"],
        s=18,
        cmap="viridis",
        alpha=0.75,
    )
    _overview_axis.scatter(
        [model_length_to_nm(result_frame[length_column][frame_index.value])],
        [model_length_to_nm(result_frame[diameter_column][frame_index.value])],
        color="red",
        s=80,
    )
    _overview_axis.set(
        xlabel="fitted length (nm)",
        ylabel="fitted diameter (nm)",
        title="Chunk result overview",
    )
    overview.colorbar(artist, ax=_overview_axis, label="Poisson score")
    overview
    return


@app.cell
def _(
    best_params,
    detector,
    fitting_args,
    frame_index,
    good,
    patterns,
    renderer,
):
    selected = frame_index.value
    observed_raw = np.asarray(patterns[selected]).reshape(-1)
    fitted_raw = reconstructed_pattern(
        fitting_args.mcmc_model, best_params, selected, detector, good
    )
    observed_image = renderer.render(normalize_pattern(observed_raw, good))
    fitted_image = renderer.render(normalize_pattern(fitted_raw, good))
    observed_log = np.log1p(observed_image)
    fitted_log = np.log1p(fitted_image)
    finite_observed = observed_log[np.isfinite(observed_log)]
    vmax = float(np.nanpercentile(finite_observed, 99.8))
    comparison, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    image_artist = axes[0].imshow(
        observed_log, origin="lower", cmap="viridis", vmin=0, vmax=vmax
    )
    axes[0].set_title("observed log(1 + I)")
    axes[1].imshow(fitted_log, origin="lower", cmap="viridis", vmin=0, vmax=vmax)
    axes[1].set_title("fitted log(1 + I)")
    for _comparison_axis in axes:
        _comparison_axis.set_xticks([])
        _comparison_axis.set_yticks([])
        _comparison_axis.set_facecolor("dimgray")
    comparison.colorbar(image_artist, ax=axes, shrink=0.8)
    comparison
    return


if __name__ == "__main__":
    app.run()
