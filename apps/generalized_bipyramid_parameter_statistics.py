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
    import yaml

    DEFAULT_WORKDIR = Path(
        "/gpfs/exfel/u/scratch/SPB/202601/p010572/fitting/"
        "au_bipyramids_selected_generalized_s4"
    )
    DEFAULT_FIGURE_DIR = DEFAULT_WORKDIR / "parameter_statistics"

    PARAMETER_COLUMNS = {
        "Length": "length_nm",
        "Middle diameter": "diameter_nm",
        "Flat-end diameter": "end_diameter_nm",
        "Aspect ratio (L/D)": "aspect_ratio",
        "End/middle radius ratio": "end_radius_ratio",
        "Bend": "bend_deg",
        "Absolute bend": "abs_bend_deg",
        "Twist": "twist_deg",
        "Absolute twist": "abs_twist_deg",
        "Corner truncation": "corner_truncation",
        "Volume": "volume_nm3",
        "Poisson score": "max_score",
    }

    FIT_BOUNDS = {
        "length_nm": (70.0, 130.0),
        "radius_nm": (10.0, 22.5),
        "end_radius_nm": (0.5, 6.0),
        "bend_deg": (-60.0, 60.0),
        "twist_deg": (-90.0, 90.0),
        "corner_truncation": (0.01, 0.45),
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
def load_provenance(workdir: Path) -> dict:
    selection_path = workdir / "selection.yaml"
    if not selection_path.is_file():
        raise FileNotFoundError(selection_path)
    provenance = yaml.safe_load(selection_path.read_text(encoding="utf-8"))
    model = provenance.get("model", {})
    if model.get("kind") != "generalized":
        raise ValueError(
            f"Expected a generalized model, found model kind {model.get('kind')!r}"
        )
    return provenance


@app.function(hide_code=True)
def load_readable_fits(
    workdir: Path, expected_score_samples: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    chunks = sorted((workdir / "chunks").glob("chunk_*.parquet"))
    if not chunks:
        raise FileNotFoundError(f"No chunk metadata found in {workdir / 'chunks'}")
    frames, audit = [], []
    for chunk in chunks:
        chunk_id = chunk.stem.removeprefix("chunk_")
        result_path = workdir / "output" / f"result_{chunk_id}.parquet"
        metadata = pl.read_parquet(chunk)
        status = "missing"
        score_samples = 0
        progress = 0.0
        if result_path.is_file():
            try:
                record = read_record_batch(str(result_path))
                parameters = pl.DataFrame(
                    flatten_structured(record.arrays["best_params"])
                )
                score_samples_array = record.arrays["score_moment0"]
                scores = pl.DataFrame(
                    {
                        "max_score": record.arrays["score_max"],
                        "score_samples": score_samples_array,
                    }
                )
                score_samples = int(np.min(score_samples_array))
                progress = min(score_samples / expected_score_samples, 1.0)
                if metadata.height != parameters.height:
                    status = "row mismatch"
                else:
                    frames.append(
                        pl.concat(
                            (metadata, parameters, scores), how="horizontal_extend"
                        ).with_columns(chunk_id=pl.lit(int(chunk_id)))
                    )
                    status = "complete" if progress >= 1 else "checkpoint"
            except Exception as error:  # a checkpoint may be atomically replaced
                status = f"unreadable: {type(error).__name__}"
        audit.append(
            {
                "chunk": int(chunk_id),
                "frames": metadata.height,
                "status": status,
                "score samples": score_samples,
                "progress (%)": round(100 * progress, 1),
            }
        )
    if not frames:
        raise FileNotFoundError(
            f"No readable fit results found in {workdir / 'output'}"
        )
    return pl.concat(frames, how="vertical"), pl.DataFrame(audit)


@app.function(hide_code=True)
def derive_parameters(raw: pl.DataFrame, nm_per_model_unit: float) -> pl.DataFrame:
    length = pl.col("particle_obj_length") * nm_per_model_unit
    radius = pl.col("particle_obj_radius") * nm_per_model_unit
    end_radius = pl.col("particle_obj_end_radius") * nm_per_model_unit
    bend = pl.col("particle_obj_bend_angle") * 180 / np.pi
    twist = pl.col("particle_obj_twist_angle") * 180 / np.pi
    corner = pl.col("particle_obj_corner_truncation")
    n_edges = pl.col("particle_obj_n_edges")

    # Unit-circumradius area of a corner-truncated regular n-gon. Each removed
    # corner triangle has edge fraction `corner` on both incident edges.
    base_area = n_edges / 2 * (2 * np.pi / n_edges).sin()
    area_factor = base_area * (
        1 - 4 * corner**2 * (np.pi / n_edges).sin() ** 2
    )
    volume = area_factor * length / 3 * (
        radius**2 + radius * end_radius + end_radius**2
    )

    bound_distances = []
    within_bound_expressions = []
    derived_expressions = {
        "length_nm": length,
        "radius_nm": radius,
        "end_radius_nm": end_radius,
        "bend_deg": bend,
        "twist_deg": twist,
        "corner_truncation": corner,
    }
    for column, (lower, upper) in FIT_BOUNDS.items():
        expression = derived_expressions[column]
        span = upper - lower
        bound_distances.extend(
            ((expression - lower) / span, (upper - expression) / span)
        )
        tolerance = 1e-12 * span
        within_bound_expressions.append(
            expression.is_between(lower - tolerance, upper + tolerance)
        )

    nearest_bound = pl.min_horizontal(bound_distances)

    derived = raw.with_columns(
        length_nm=length,
        radius_nm=radius,
        diameter_nm=2 * radius,
        end_radius_nm=end_radius,
        end_diameter_nm=2 * end_radius,
        bend_deg=bend,
        abs_bend_deg=bend.abs(),
        twist_deg=twist,
        abs_twist_deg=twist.abs(),
        corner_truncation=corner,
        aspect_ratio=length / (2 * radius),
        end_radius_ratio=end_radius / radius,
        volume_nm3=volume,
        nearest_bound_fraction=nearest_bound.clip(lower_bound=0),
        within_declared_bounds=pl.all_horizontal(within_bound_expressions),
    )

    q = derived["particle_rot"].to_numpy().astype(np.float64, copy=True)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    # mc-spi uses scalar-first quaternions. The model's long axis is local y,
    # so the second rotation-matrix column gives its laboratory direction.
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
def select_fits(
    derived: pl.DataFrame,
    score_quantile: float,
    bound_margin_fraction: float,
    expected_n_edges: int,
    expected_segments: int,
):
    finite_columns = (
        "length_nm",
        "radius_nm",
        "end_radius_nm",
        "bend_deg",
        "twist_deg",
        "corner_truncation",
        "max_score",
    )
    topology = (
        (pl.col("particle_obj_n_edges") == expected_n_edges)
        & (pl.col("particle_obj_segments_per_half") == expected_segments)
    )
    finite = pl.all_horizontal(pl.col(name).is_finite() for name in finite_columns)
    topology_fits = derived.filter(topology)
    finite_fits = topology_fits.filter(finite)
    bounded_fits = finite_fits.filter(pl.col("within_declared_bounds"))
    score_cut = float(bounded_fits["max_score"].quantile(score_quantile))
    score_fits = bounded_fits.filter(pl.col("max_score") >= score_cut)
    selected = score_fits.filter(
        pl.col("nearest_bound_fraction") >= bound_margin_fraction
    )
    audit = pl.DataFrame(
        {
            "stage": [
                "readable fits",
                f"topology n={expected_n_edges}, segments={expected_segments}",
                "finite parameters",
                "within declared fitted bounds",
                f"score ≥ {score_cut:.4g}",
                f"≥ {100 * bound_margin_fraction:.1f}% of range from bounds",
            ],
            "frames": [
                derived.height,
                topology_fits.height,
                finite_fits.height,
                bounded_fits.height,
                score_fits.height,
                selected.height,
            ],
        }
    )
    return selected, audit, score_cut


@app.function(hide_code=True)
def parameter_summary(data: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for label, column in PARAMETER_COLUMNS.items():
        values = data[column].to_numpy()
        rows.append(
            {
                "parameter": label,
                "median": float(np.median(values)),
                "q25": float(np.quantile(values, 0.25)),
                "q75": float(np.quantile(values, 0.75)),
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }
        )
    return pl.DataFrame(rows)


@app.function(hide_code=True)
def distribution_figure(data: pl.DataFrame):
    specs = [
        ("length_nm", "length (nm)", FIT_BOUNDS["length_nm"]),
        ("diameter_nm", "middle diameter (nm)", (20, 45)),
        ("end_diameter_nm", "flat-end diameter (nm)", (1, 12)),
        ("bend_deg", "bend (degrees)", FIT_BOUNDS["bend_deg"]),
        ("twist_deg", "twist (degrees)", FIT_BOUNDS["twist_deg"]),
        (
            "corner_truncation",
            "corner truncation",
            FIT_BOUNDS["corner_truncation"],
        ),
        ("aspect_ratio", "aspect ratio L/D", None),
        ("volume_nm3", "volume (nm³)", None),
        ("max_score", "Poisson score", None),
    ]
    figure, axes = plt.subplots(3, 3, figsize=(14, 11), constrained_layout=True)
    for axis, (column, label, bounds) in zip(axes.flat, specs, strict=True):
        values = data[column].to_numpy()
        median = float(np.median(values))
        axis.hist(values, bins=60, color="#2878b5", alpha=0.85)
        axis.axvline(median, color="#c82423", label=f"median {median:.3g}")
        if bounds is not None:
            for bound in bounds:
                axis.axvline(bound, color="black", linestyle=":", alpha=0.45)
        axis.set(xlabel=label, ylabel="frames")
        axis.legend(frameon=False)
    return figure


@app.function(hide_code=True)
def deformation_figure(data: pl.DataFrame):
    figure, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    scored = axes[0, 0].hexbin(
        data["diameter_nm"],
        data["length_nm"],
        C=data["max_score"],
        reduce_C_function=np.mean,
        gridsize=50,
        mincnt=1,
        cmap="viridis",
    )
    axes[0, 0].set(
        xlabel="middle diameter (nm)",
        ylabel="length (nm)",
        title="Dimensions and mean fit score",
    )
    figure.colorbar(scored, ax=axes[0, 0], label="mean Poisson score")
    axes[0, 1].hexbin(
        data["bend_deg"],
        data["twist_deg"],
        gridsize=55,
        mincnt=1,
        bins="log",
        cmap="magma",
    )
    axes[0, 1].set(
        xlabel="bend (degrees)", ylabel="twist (degrees)", title="Deformation modes"
    )
    axes[1, 0].hexbin(
        data["corner_truncation"],
        data["end_diameter_nm"],
        gridsize=50,
        mincnt=1,
        bins="log",
        cmap="Blues",
    )
    axes[1, 0].set(
        xlabel="corner truncation",
        ylabel="flat-end diameter (nm)",
        title="Two truncation mechanisms",
    )
    axes[1, 1].hexbin(
        data["abs_bend_deg"],
        data["aspect_ratio"],
        C=data["max_score"],
        reduce_C_function=np.mean,
        gridsize=50,
        mincnt=1,
        cmap="cividis",
    )
    axes[1, 1].set(
        xlabel="absolute bend (degrees)",
        ylabel="aspect ratio L/D",
        title="Bending versus elongation",
    )
    return figure


@app.function(hide_code=True)
def correlation_figure(data: pl.DataFrame):
    columns = [
        "length_nm",
        "diameter_nm",
        "end_diameter_nm",
        "bend_deg",
        "twist_deg",
        "corner_truncation",
        "max_score",
    ]
    labels = ["length", "diameter", "end D", "bend", "twist", "corner", "score"]
    correlation = np.corrcoef(data.select(columns).to_numpy(), rowvar=False)
    figure, axis = plt.subplots(figsize=(7.5, 6.5), constrained_layout=True)
    image = axis.imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm")
    axis.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels=labels)
    for row in range(len(labels)):
        for column in range(len(labels)):
            axis.text(
                column,
                row,
                f"{correlation[row, column]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
            )
    figure.colorbar(image, ax=axis, label="Pearson correlation")
    axis.set_title("Fitted-parameter correlation matrix")
    return figure


@app.function(hide_code=True)
def boundary_figure(data: pl.DataFrame):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    distance = 100 * data["nearest_bound_fraction"].to_numpy()
    axes[0].hist(distance, bins=60, color="#d17a22", alpha=0.85)
    axes[0].set(
        xlabel="distance to nearest fitted bound (% of parameter range)",
        ylabel="frames",
        title="Boundary pile-up diagnostic",
    )
    axes[1].hexbin(
        distance,
        data["max_score"],
        gridsize=50,
        mincnt=1,
        bins="log",
        cmap="Greens",
    )
    axes[1].set(
        xlabel="distance to nearest bound (%)",
        ylabel="Poisson score",
        title="Fit quality near bounds",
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
    for axis, label in zip(axes, "xyz", strict=True):
        axis.hist(
            data[f"angle_{label}_deg"],
            bins=np.linspace(0, 90, 46),
            color="#6f4e9c",
        )
        axis.set(xlabel=f"angle to lab {label} (degrees)", ylabel="frames")
    figure.suptitle("Generalized bipyramid long-axis orientation (axis sign identified)")
    return figure


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Generalized bipyramid MCMC: parameter statistics

    This notebook analyses the bent, twisted, corner-truncated bipyramid fit.
    It audits checkpoint completeness before interpreting results, verifies the
    fixed topology, converts normalized `mc_spi` lengths to nm using the saved
    wavelength and detector Ewald radius, and makes all selection cuts visible.

    The signed **bend** is the total centreline tangent deflection in the model
    x-y plane. The signed **twist** is the upper-versus-lower cross-section
    rotation about the local centreline. Their signs are body-frame quantities;
    inspect absolute values as well when global orientation or particle symmetry
    makes the sign physically ambiguous.

    Volume uses the analytic swept-cross-section volume. Corner truncation is
    included in the regular-polygon area, while bend and twist preserve volume
    in the continuous sweep definition.
    """)
    return


@app.cell(hide_code=True)
def _():
    app_mode = mo.app_meta().mode

    def cli(
        workdir=str(DEFAULT_WORKDIR),
        output_dir=None,
        score_quantile=0.10,
        bound_margin_fraction=0.0,
    ):
        return dict(
            workdir=workdir,
            output_dir=output_dir or str(Path(workdir) / "parameter_statistics"),
            score_quantile=score_quantile,
            bound_margin_fraction=bound_margin_fraction,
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
    bound_ui = mo.ui.slider(
        0.0,
        0.10,
        value=0.0,
        step=0.005,
        label="minimum distance from fitted bounds (range fraction)",
    )
    load_ui = mo.ui.run_button(label="Load latest fitting checkpoints")
    mo.vstack(
        (workdir_ui, mo.hstack((score_ui, bound_ui)), load_ui)
    ) if app_mode != "script" else None
    return bound_ui, load_ui, score_ui, workdir_ui


@app.cell
def _(app_mode, bound_ui, cli_config, load_ui, score_ui, workdir_ui):
    if app_mode == "script":
        config = cli_config
    else:
        mo.stop(
            not load_ui.value,
            mo.md("Choose the settings, then click **Load latest fitting checkpoints**."),
        )
        config = dict(
            workdir=workdir_ui.value,
            output_dir=str(DEFAULT_FIGURE_DIR),
            score_quantile=score_ui.value,
            bound_margin_fraction=bound_ui.value,
        )
    return (config,)


@app.cell
def _(config):
    workdir = Path(config["workdir"]).expanduser().resolve()
    provenance = load_provenance(workdir)
    model_info = provenance["model"]
    mcmc_info = provenance["mcmc"]
    expected_score_samples = int(
        mcmc_info["num_steps"] * mcmc_info["samples_per_step"]
    )
    nm_per_model_unit = float(
        model_info["wavelength_nm"] * model_info["ewald_radius"]
    )
    raw_fits, chunk_audit = load_readable_fits(workdir, expected_score_samples)
    derived_fits = derive_parameters(raw_fits, nm_per_model_unit)
    selected_fits, selection_audit, score_cut = select_fits(
        derived_fits,
        float(config["score_quantile"]),
        float(config["bound_margin_fraction"]),
        int(model_info["n_edges"]),
        int(model_info["segments_per_half"]),
    )
    mo.stop(
        selected_fits.is_empty(),
        mo.callout("No fits remain after selection.", kind="danger"),
    )
    summary = parameter_summary(selected_fits)
    return (
        chunk_audit,
        derived_fits,
        model_info,
        score_cut,
        selected_fits,
        selection_audit,
        summary,
    )


@app.cell(hide_code=True)
def _(
    chunk_audit,
    derived_fits,
    model_info,
    score_cut,
    selected_fits,
    selection_audit,
    summary,
):
    complete = chunk_audit.filter(pl.col("status") == "complete").height
    readable = chunk_audit.filter(pl.col("status").is_in(("complete", "checkpoint"))).height
    total = chunk_audit.height
    completeness_kind = "success" if complete == total else "warn"
    mo.vstack(
        (
            mo.callout(
                f"Loaded **{derived_fits.height:,} frames** from **{readable}/{total} readable chunks**; "
                f"**{complete}/{total}** have reached all configured MCMC evaluations. "
                "Reload after running jobs write a newer checkpoint.",
                kind=completeness_kind,
            ),
            mo.md(
                f"Fixed topology: **n={model_info['n_edges']}**, "
                f"**{model_info['segments_per_half']} sweep segments per half**. "
                f"Score threshold: **{score_cut:.4g}**. Selected fits: "
                f"**{selected_fits.height:,}**."
            ),
            mo.hstack(
                (
                    mo.ui.table(chunk_audit, selection=None),
                    mo.ui.table(selection_audit, selection=None),
                )
            ),
            mo.md("## Selected-fit summary"),
            mo.ui.table(summary, selection=None),
        )
    )
    return


@app.cell(hide_code=True)
def _(selected_fits):
    mo.md(
        "## Parameter distributions\nDotted lines mark fitted bounds; red lines mark medians."
    )
    distribution_figure(selected_fits)
    return


@app.cell(hide_code=True)
def _(selected_fits):
    mo.md("## Dimensions and deformation correlations")
    deformation_figure(selected_fits)
    return


@app.cell(hide_code=True)
def _(selected_fits):
    mo.md("## Linear correlation matrix")
    correlation_figure(selected_fits)
    return


@app.cell(hide_code=True)
def _(derived_fits):
    mo.md(
        "## Search-bound diagnostic\nThis uses all finite readable fits before score selection."
    )
    boundary_figure(derived_fits.filter(pl.col("nearest_bound_fraction").is_finite()))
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
    _figure, _run_summary = run_figure(selected_fits, parameter_ui.value)
    mo.vstack(
        (
            mo.md("## Run dependence"),
            _figure,
            mo.ui.table(_run_summary, selection=None),
        )
    )
    return


@app.cell(hide_code=True)
def _(selected_fits):
    mo.md(
        "## Orientation diagnostic\nThe long-axis sign is identified because the particle is end-symmetric."
    )
    orientation_figure(selected_fits)
    return


@app.cell(hide_code=True)
def _(app_mode, chunk_audit, config, selected_fits, selection_audit, summary):
    if app_mode == "script":
        matplotlib.use("Agg", force=True)
        output_dir = Path(config["output_dir"]).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        _figures = {
            "parameter_distributions": distribution_figure(selected_fits),
            "deformation_correlations": deformation_figure(selected_fits),
            "correlation_matrix": correlation_figure(selected_fits),
            "boundary_diagnostic": boundary_figure(selected_fits),
            "orientation": orientation_figure(selected_fits),
        }
        _figures["length_by_run"], _script_run_summary = run_figure(
            selected_fits, "length_nm"
        )
        for _name, _plot in _figures.items():
            _plot.savefig(output_dir / f"{_name}.png", dpi=200)
            plt.close(_plot)
        selected_fits.write_parquet(
            output_dir / "selected_fits.parquet", compression="zstd"
        )
        selection_audit.write_csv(output_dir / "selection_audit.csv")
        chunk_audit.write_csv(output_dir / "chunk_audit.csv")
        summary.write_csv(output_dir / "parameter_summary.csv")
        _script_run_summary.write_csv(output_dir / "length_by_run.csv")
        print(f"Wrote generalized fitting analysis to {output_dir}")
    return


if __name__ == "__main__":
    app.run()
