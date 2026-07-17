import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")

with app.setup(hide_code=True):
    from pathlib import Path

    import fire
    import marimo as mo
    import matplotlib
    import matplotlib.pyplot as plt
    from mc_spi._records_io import read_record_batch
    import numpy as np
    import polars as pl

    from spb_pipeline.fitting import model_length_to_nm

    DEFAULT_WORKDIR = Path(
        "/gpfs/exfel/u/scratch/SPB/202601/p010572/fitting/"
        "au_bipyramids_selected_fivefold"
    )
    DEFAULT_FIGURE_DIR = DEFAULT_WORKDIR / "parameter_statistics"
    PARAMETER_COLUMNS = {
        "Length": "length_nm",
        "Diameter": "diameter_nm",
        "Flat-tip diameter": "tip_diameter_nm",
        "Aspect ratio (L/D)": "aspect_ratio",
        "Flat-tip ratio": "tip_ratio",
        "Volume": "volume_nm3",
        "Poisson score": "max_score",
    }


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
def load_completed_fits(workdir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    chunks = sorted((workdir / "chunks").glob("chunk_*.parquet"))
    if not chunks:
        raise FileNotFoundError(f"No chunk metadata found in {workdir / 'chunks'}")
    frames, audit = [], []
    for chunk in chunks:
        chunk_id = chunk.stem.removeprefix("chunk_")
        result_path = workdir / "output" / f"result_{chunk_id}.parquet"
        metadata = pl.read_parquet(chunk)
        status = "missing"
        if result_path.is_file():
            record = read_record_batch(str(result_path))
            parameters = pl.DataFrame(flatten_structured(record.arrays["best_params"]))
            scores = pl.DataFrame({"max_score": record.arrays["score_max"]})
            if metadata.height != parameters.height:
                status = "row mismatch"
            else:
                frames.append(
                    pl.concat(
                        (metadata, parameters, scores), how="horizontal_extend"
                    ).with_columns(chunk_id=pl.lit(int(chunk_id)))
                )
                status = "complete"
        audit.append(
            {"chunk": int(chunk_id), "frames": metadata.height, "status": status}
        )
    if not frames:
        raise FileNotFoundError(
            f"No readable fit results found in {workdir / 'output'}"
        )
    return pl.concat(frames, how="vertical"), pl.DataFrame(audit)


@app.function(hide_code=True)
def derive_parameters(raw: pl.DataFrame) -> pl.DataFrame:
    nm_per_model_unit = model_length_to_nm(1.0)
    length = pl.col("particle_obj_length") * nm_per_model_unit
    diameter = pl.col("particle_obj_diameter") * nm_per_model_unit
    tip = pl.col("particle_obj_tip_diameter") * nm_per_model_unit
    # Cross-sectional area of a regular pentagon expressed via circumdiameter.
    area_scale = 5 / 8 * np.sin(2 * np.pi / 5)
    equator_area = area_scale * diameter**2
    tip_area = area_scale * tip**2
    # Two equal pentagonal frusta, together spanning the fitted total length.
    volume = length / 3 * (equator_area + (equator_area * tip_area).sqrt() + tip_area)
    derived = raw.with_columns(
        length_nm=length,
        diameter_nm=diameter,
        tip_diameter_nm=tip,
        aspect_ratio=length / diameter,
        tip_ratio=tip / diameter,
        volume_nm3=volume,
    )
    # NumPy exposes the fixed-size quaternion field as a 2D array; Polars keeps
    # that field as one Array column when the structured record is flattened.
    q = derived["particle_rot"].to_numpy()
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    # mc-spi stores scalar-first quaternions. The second column of R is the
    # particle's long (model-y) axis in laboratory coordinates.
    w, x, y, z = q.T
    long_axis = np.column_stack(
        (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x))
    )
    angles = np.degrees(np.arccos(np.clip(np.abs(long_axis), 0, 1)))
    return derived.with_columns(
        angle_x_deg=pl.Series(angles[:, 0]),
        angle_y_deg=pl.Series(angles[:, 1]),
        angle_z_deg=pl.Series(angles[:, 2]),
    )


@app.function(hide_code=True)
def select_fits(derived: pl.DataFrame, score_quantile: float, edge_margin_nm: float):
    score_cut = float(derived["max_score"].quantile(score_quantile))
    finite = pl.all_horizontal(
        pl.col(name).is_finite()
        for name in ("length_nm", "diameter_nm", "tip_diameter_nm", "max_score")
    )
    away_from_bounds = (
        pl.col("length_nm").is_between(70 + edge_margin_nm, 130 - edge_margin_nm)
        & pl.col("diameter_nm").is_between(20 + edge_margin_nm, 45 - edge_margin_nm)
        & pl.col("tip_diameter_nm").is_between(1 + edge_margin_nm, 12 - edge_margin_nm)
    )
    selected = derived.filter(
        finite, pl.col("max_score") >= score_cut, away_from_bounds
    )
    audit = pl.DataFrame(
        {
            "stage": [
                "completed fits",
                f"score ≥ {score_cut:.3g}",
                "away from search bounds",
            ],
            "frames": [
                derived.height,
                derived.filter(finite, pl.col("max_score") >= score_cut).height,
                selected.height,
            ],
        }
    )
    return selected, audit, score_cut


@app.function(hide_code=True)
def distribution_figure(data: pl.DataFrame):
    specs = [
        ("length_nm", "length (nm)"),
        ("diameter_nm", "diameter (nm)"),
        ("tip_diameter_nm", "flat-tip diameter (nm)"),
        ("aspect_ratio", "aspect ratio L/D"),
        ("volume_nm3", "volume (nm³)"),
        ("max_score", "Poisson score"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for axis, (column, label) in zip(axes.flat, specs, strict=True):
        values = data[column].to_numpy()
        axis.hist(values, bins=60, color="#2878b5", alpha=0.85)
        axis.axvline(
            np.median(values), color="#c82423", label=f"median {np.median(values):.3g}"
        )
        axis.set(xlabel=label, ylabel="frames")
        axis.legend(frameon=False)
    return figure


@app.function(hide_code=True)
def correlation_figure(data: pl.DataFrame):
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    artist = axes[0].hexbin(
        data["diameter_nm"],
        data["length_nm"],
        C=data["max_score"],
        reduce_C_function=np.mean,
        gridsize=50,
        mincnt=1,
        cmap="viridis",
    )
    axes[0].set(
        xlabel="diameter (nm)", ylabel="length (nm)", title="Shape and mean fit score"
    )
    figure.colorbar(artist, ax=axes[0], label="mean Poisson score")
    axes[1].hexbin(
        data["tip_diameter_nm"],
        data["diameter_nm"],
        gridsize=50,
        mincnt=1,
        bins="log",
        cmap="Blues",
    )
    axes[1].set(
        xlabel="flat-tip diameter (nm)", ylabel="diameter (nm)", title="Tip truncation"
    )
    return figure


@app.function(hide_code=True)
def run_figure(data: pl.DataFrame, parameter: str):
    summary = (
        data.group_by("run")
        .agg(
            frames=pl.len(),
            median=pl.col(parameter).median(),
            q25=pl.col(parameter).quantile(0.25),
            q75=pl.col(parameter).quantile(0.75),
        )
        .sort("run")
    )
    figure, axis = plt.subplots(figsize=(13, 4.5), constrained_layout=True)
    axis.errorbar(
        summary["run"],
        summary["median"],
        yerr=np.vstack(
            (summary["median"] - summary["q25"], summary["q75"] - summary["median"])
        ),
        fmt="o",
        ms=4,
        capsize=2,
        color="#2878b5",
    )
    axis.set(
        xlabel="run",
        ylabel=parameter.replace("_", " "),
        title="Per-run median and interquartile range",
    )
    axis.grid(alpha=0.2)
    return figure, summary


@app.function(hide_code=True)
def orientation_figure(data: pl.DataFrame):
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for axis, lab in zip(axes, "xyz", strict=True):
        axis.hist(
            data[f"angle_{lab}_deg"], bins=np.linspace(0, 90, 46), color="#6f4e9c"
        )
        axis.set(xlabel=f"angle to lab {lab} (degrees)", ylabel="frames")
    figure.suptitle("Five-fold bipyramid long-axis orientation (axis sign identified)")
    return figure


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Five-fold bipyramid fitting: parameter statistics

    This notebook follows the staged methodology of `reference/parameter_stat_notebook.py`:
    audit the inputs, derive physical parameters, make the fit selection explicit, then inspect
    parameter distributions, correlations, run dependence, and orientation. Unlike that older
    capped-cylinder analysis, this notebook uses the current flat-tip pentagonal-bipyramid model
    and joins every completed MCMC result to its stable chunk metadata.

    Dimensions stored by `mc-spi` are dimensionless coordinates conjugate to
    `q / ewald_radius`; they are converted here with
    `length_nm = model_length * wavelength_nm * ewald_radius`. The volume is the exact
    regular-pentagonal two-frustum volume implied by length, diameter, and flat-tip diameter.
    """)
    return


@app.cell(hide_code=True)
def _():
    app_mode = mo.app_meta().mode

    def cli(
        workdir=str(DEFAULT_WORKDIR),
        output_dir=str(DEFAULT_FIGURE_DIR),
        score_quantile=0.10,
        edge_margin_nm=0.0,
    ):
        return dict(
            workdir=workdir,
            output_dir=output_dir,
            score_quantile=score_quantile,
            edge_margin_nm=edge_margin_nm,
        )

    cli_config = fire.Fire(cli) if app_mode == "script" else None
    return app_mode, cli_config


@app.cell(hide_code=True)
def _(app_mode):
    workdir_ui = mo.ui.text(
        value=str(DEFAULT_WORKDIR), label="MCMC work directory", full_width=True
    )
    score_ui = mo.ui.slider(
        0.0, 0.5, value=0.10, step=0.01, label="reject lowest score fraction"
    )
    margin_ui = mo.ui.slider(
        0.0, 3.0, value=0.0, step=0.1, label="search-bound margin (nm)"
    )
    load_ui = mo.ui.run_button(label="Load fitting results")
    mo.vstack(
        (workdir_ui, mo.hstack((score_ui, margin_ui)), load_ui)
    ) if app_mode != "script" else None
    return load_ui, margin_ui, score_ui, workdir_ui


@app.cell
def _(app_mode, cli_config, load_ui, margin_ui, score_ui, workdir_ui):
    if app_mode == "script":
        config = cli_config
    else:
        mo.stop(
            not load_ui.value,
            mo.md(
                "Choose the selection settings, then click **Load fitting results**."
            ),
        )
        config = dict(
            workdir=workdir_ui.value,
            output_dir=str(DEFAULT_FIGURE_DIR),
            score_quantile=score_ui.value,
            edge_margin_nm=margin_ui.value,
        )
    return (config,)


@app.cell
def _(config):
    workdir = Path(config["workdir"]).expanduser().resolve()
    raw_fits, chunk_audit = load_completed_fits(workdir)
    derived_fits = derive_parameters(raw_fits)
    selected_fits, selection_audit, score_cut = select_fits(
        derived_fits, float(config["score_quantile"]), float(config["edge_margin_nm"])
    )
    mo.stop(
        selected_fits.is_empty(),
        mo.callout("No fits remain after selection.", kind="danger"),
    )
    return chunk_audit, derived_fits, score_cut, selected_fits, selection_audit


@app.cell(hide_code=True)
def _(chunk_audit, derived_fits, score_cut, selected_fits, selection_audit):
    completed = chunk_audit.filter(pl.col("status") == "complete").height
    total = chunk_audit.height
    completeness_kind = "success" if completed == total else "warn"
    mo.vstack(
        (
            mo.callout(
                f"Loaded **{derived_fits.height:,} frames** from **{completed}/{total} chunks**. "
                f"This is {'a complete' if completed == total else 'a partial'} result set.",
                kind=completeness_kind,
            ),
            mo.md(
                f"The score threshold is **{score_cut:.4g}**; **{selected_fits.height:,}** fits remain."
            ),
            mo.ui.table(selection_audit, selection=None),
        )
    )
    return


@app.cell(hide_code=True)
def _(selected_fits):
    mo.md(
        "## Parameter distributions\nMedians are shown in red; tails and pile-ups reveal weakly constrained fits."
    )
    distribution_figure(selected_fits)
    return


@app.cell(hide_code=True)
def _(selected_fits):
    mo.md(
        "## Shape correlations\nColor in the left panel is the mean fit score, not frame density."
    )
    correlation_figure(selected_fits)
    return


@app.cell(hide_code=True)
def _():
    parameter_ui = mo.ui.dropdown(
        options=PARAMETER_COLUMNS, value="Length", label="parameter by run"
    )
    parameter_ui
    return (parameter_ui,)


@app.cell(hide_code=True)
def _(parameter_ui, selected_fits):
    _figure, run_summary = run_figure(selected_fits, parameter_ui.value)
    mo.vstack(
        (mo.md("## Run dependence"), _figure, mo.ui.table(run_summary, selection=None))
    )
    return


@app.cell(hide_code=True)
def _(selected_fits):
    mo.md(
        "## Orientation diagnostic\nThe bipyramid is inversion-symmetric, so axis direction signs are identified."
    )
    orientation_figure(selected_fits)
    return


@app.cell(hide_code=True)
def _(app_mode, config, selected_fits, selection_audit):
    if app_mode == "script":
        matplotlib.use("Agg", force=True)
        output_dir = Path(config["output_dir"]).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        figures = {
            "parameter_distributions": distribution_figure(selected_fits),
            "shape_correlations": correlation_figure(selected_fits),
            "orientation": orientation_figure(selected_fits),
        }
        figures["length_by_run"], script_run_summary = run_figure(
            selected_fits, "length_nm"
        )
        for name, figure in figures.items():
            figure.savefig(output_dir / f"{name}.png", dpi=200)
            plt.close(figure)
        selected_fits.write_parquet(
            output_dir / "selected_fits.parquet", compression="zstd"
        )
        selection_audit.write_csv(output_dir / "selection_audit.csv")
        script_run_summary.write_csv(output_dir / "length_by_run.csv")
        print(f"Wrote fitting analysis to {output_dir}")
    return


if __name__ == "__main__":
    app.run()
