import marimo

__generated_with = "0.23.5"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    from pathlib import Path
    from typing import Any, Callable, cast
    import emcfile as ef
    import fire
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    import quaternion as quat
    from loguru import logger
    from scipy.ndimage import gaussian_filter
    from scipy.stats import binned_statistic_2d
    from xfel5682.db import hits
    from xfel5682.mcmc.ana import MetaInfo

    TO_NM = 4000 * 0.20667

    def cap_diameter(S):
        return S.cylinder.obj.cap_r * 2 * TO_NM

    def diameter(S):
        return S.cylinder.obj.r * 2 * TO_NM

    def l_total(S):
        return (S.cylinder.obj.cap_r * 2 + S.cylinder.obj.c_l) * TO_NM

    def volume(S):
        return (
            S.cylinder.obj.r**2
            * (4 / 3 * S.cylinder.obj.cap_r + S.cylinder.obj.c_l)
            * np.pi * TO_NM**3
        )

    def area(S):
        radius = S.cylinder.obj.r
        cap_radius = S.cylinder.obj.cap_r
        return (
            4 * np.pi * ((2 * (radius * cap_radius) ** 1.6 + radius**3.2) / 3) ** (1 / 1.6)
            + 2 * np.pi * radius * S.cylinder.obj.c_l
        ) * TO_NM**2

    def proc_mca(mca):
        """Decode capped-cylinder fits and apply parameter_stat.py's fit cuts."""
        if "max_score" not in mca.columns and "max_cc" in mca.columns:
            mca = mca.rename({"max_cc": "max_score"})
        q = mca.select(pl.col.best_params.sh.get("cylinder.rot")).to_series().to_numpy()
        angles = np.arccos(
            np.clip(np.abs(quat.as_rotation_matrix(quat.from_float_array(q))[:, :, 2]).T, 0, 1)
        )
        mca = (
            mca.with_columns(
                diameter=pl.col.best_params.sh.get("cylinder.obj.r") * 2 * TO_NM,
                dcap=pl.col.best_params.sh.get("cylinder.obj.cap_r") * 2 * TO_NM,
                l_total=(
                    pl.col.best_params.sh.get("cylinder.obj.cap_r") * 2
                    + pl.col.best_params.sh.get("cylinder.obj.c_l")
                ) * TO_NM,
                cl=pl.col.best_params.sh.get("cylinder.obj.c_l") * TO_NM,
                volume=(
                    pl.col.best_params.sh.get("cylinder.obj.r") ** 2
                    * (
                        4 / 3 * pl.col.best_params.sh.get("cylinder.obj.cap_r")
                        + pl.col.best_params.sh.get("cylinder.obj.c_l")
                    )
                    * np.pi * TO_NM**3
                ),
                area=(
                    4 * np.pi * (
                        (
                            2 * (
                                pl.col.best_params.sh.get("cylinder.obj.r")
                                * pl.col.best_params.sh.get("cylinder.obj.cap_r")
                            ) ** 1.6
                            + pl.col.best_params.sh.get("cylinder.obj.r") ** 3.2
                        ) / 3
                    ) ** (1 / 1.6)
                    + 2 * np.pi * pl.col.best_params.sh.get("cylinder.obj.r")
                    * pl.col.best_params.sh.get("cylinder.obj.c_l")
                ) * TO_NM**2,
                ellipsoid_vol=(
                    mca.select(pl.col.best_params.sh.get("ellipsoid.obj.r") * TO_NM)["r"]
                    .to_numpy().prod(axis=1) * (4 / 3 * np.pi)
                ),
                ellipsoid_intensity=pl.col.best_params.sh.get("ellipsoid.obj.intensity"),
                angle_x_rad=angles[0], angle_y_rad=angles[1], angle_z_rad=angles[2],
            )
            .with_columns(
                doverl=pl.col.diameter / pl.col.l_total,
                loverd=pl.col.l_total / pl.col.diameter,
            )
            .filter(
                pl.col.max_score > -11.4,
                pl.col.dcap > 4,
                (pl.col.diameter > 25) | (pl.col.l_total > 25),
                pl.col.diameter < 100,
                pl.col.l_total < 100,
                abs(pl.col.ellipsoid_intensity) < 0.095,
            )
        )
        hit_info = (
            hits.filter((pl.col.trainId % 10) != 9)
            .join(mca.lazy(), on="hitId")
            .select("hitId", "aligned_delay_ps")
            .collect()
        )
        return mca.join(hit_info, on="hitId")

    def pretty_pump_info(info):
        answer = f"{info.fluence:.1f}"
        answer += {"circular": "⟳", "vertical": "↕"}.get(info.polarization, "")
        answer += {"short": "⤇", "long": "⟾"}.get(info.pump_type, "")
        return answer

    def fig_output(func) -> Callable[..., Any]:
        """Let one plot function target the browser's Axes or a CLI file."""
        def wrapper(*args, output=None, data_output=None, **kwargs):
            if output is None:
                fig, axes = None, plt.gca()
            elif isinstance(output, (str, Path)):
                fig, axes = plt.subplots(figsize=(5, 5))
                axes.set_box_aspect(1)
            elif isinstance(output, plt.Axes):
                fig, axes = None, output
            else:
                raise ValueError(f"Invalid output: {output}")
            kwargs["axes"] = axes
            if data_output is not None:
                kwargs["return_data"] = True
            data = None
            try:
                answer = func(*args, **kwargs)
                if data_output is not None:
                    answer, data = answer
            finally:
                if fig is not None:
                    fig.savefig(cast(str, output), dpi=300)
                    plt.close(fig)
            if data_output is not None and data is not None:
                ef.write_obj_h5(data_output, data, overwrite=True)
            return answer
        return wrapper

    @fig_output
    def para2d_dist(para_x, para_y, axes, meta_info, xlabel, ylabel,
                    binned_kargs=None, imshow_kargs=None, return_data=False):
        binned_kargs = {} if binned_kargs is None else binned_kargs
        imshow_kargs = {} if imshow_kargs is None else imshow_kargs
        if binned_kargs.get("values") is None:
            binned_kargs.update(values=None, statistic="count")
        stat = binned_statistic_2d(para_x, para_y, **binned_kargs)
        image = axes.imshow(
            stat.statistic.T,
            extent=[stat.x_edge[0], stat.x_edge[-1], stat.y_edge[0], stat.y_edge[-1]],
            origin="lower", **imshow_kargs,
        )
        plt.colorbar(image, ax=axes)
        axes.set(xlabel=xlabel, ylabel=ylabel, title=pretty_pump_info(meta_info))
        if return_data:
            return (para_x, para_y), stat._asdict()
        return para_x, para_y

    def para_vs_t_layout(fig, hist=False):
        names, ratios = [], []
        if hist:
            names.append(["left"]); ratios.append(1)
        names.append(["dist"]); ratios.append(4)
        if hist:
            names.append(["right"]); ratios.append(1)
        fig.set_size_inches(sum(ratios) / 6 * 9, 4)
        axes = fig.subplot_mosaic(names, width_ratios=ratios)
        dist = axes["dist"]
        dist.spines[["top", "right"]].set_visible(False)
        left = axes.get("left")
        right = axes.get("right")
        if left is not None:
            dist.set_yticklabels([]); left.invert_xaxis(); left.set_xticks([])
            left.spines[["top", "bottom", "right"]].set_visible(False)
        if right is not None:
            right.set_yticklabels([]); right.set_xticks([])
            right.spines[["top", "bottom", "right"]].set_visible(False)
        return dist, left, right

    @fig_output
    def para_vs_t(mc, axes, ylabel, parameter, meta_info, hist=False,
                  normalize_t=True, return_data=False, gaussian_sigma=0,
                  binned_kargs=None, vrange_percentile=(8, 95), callback=None):
        values = mc.select(parameter).to_numpy().ravel() if isinstance(parameter, pl.Expr) else parameter(mc)
        delay = mc.select("aligned_delay_ps").to_numpy().ravel()
        bin_args = {"bins": 120, "statistic": "sum"}
        if binned_kargs is not None:
            bin_args.update(binned_kargs)
        distribution = binned_statistic_2d(values, delay, np.ones_like(values), **bin_args)
        probability = distribution.statistic
        if normalize_t:
            probability = probability / probability.mean(0)
        probability[np.isnan(probability)] = 0
        fig = axes.figure
        fig.clf()
        image = probability if gaussian_sigma == 0 else gaussian_filter(probability, gaussian_sigma)
        dist, left, right = para_vs_t_layout(fig, hist)
        dist.imshow(
            image, origin="lower",
            extent=(distribution.y_edge.min(), distribution.y_edge.max(),
                    distribution.x_edge.min(), distribution.x_edge.max()),
            aspect="auto", cmap="GnBu",
            vmin=np.percentile(probability.ravel(), vrange_percentile[0]),
            vmax=np.percentile(probability.ravel(), vrange_percentile[1]),
        )
        dist.set(xlabel="Delay ($t$) / ps", title=pretty_pump_info(meta_info))
        if left is None:
            dist.set_ylabel(ylabel)
        else:
            left.hist(values[delay < 0], bins=100, orientation="horizontal", color="#d1edcb")
            left.set(ylabel=ylabel, title="$t < 0$")
        if right is not None:
            threshold = round(float(np.percentile(delay, 95)), 1)
            right.hist(values[delay > threshold], bins=100, orientation="horizontal", color="#d1edcb")
            right.set_title(f"$t > {threshold:.1f}$")
        fig.tight_layout()
        if callback is not None:
            callback(dist, left, right)
        if return_data:
            data = distribution._asdict(); data.pop("binnumber")
            return mc, data
        return mc

    ROOT = Path(__file__).resolve().parent
    DEFAULT_RESULT_DIR = ROOT / "result_capcylinder_start"
    DEFAULT_OUTPUT_DIR = ROOT / "figure_capcylinder_notebook"
    return (
        DEFAULT_OUTPUT_DIR,
        DEFAULT_RESULT_DIR,
        MetaInfo,
        Path,
        fire,
        hits,
        logger,
        mo,
        np,
        para2d_dist,
        para_vs_t,
        pl,
        plt,
        proc_mca,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Capped-cylinder parameter statistics

    This standalone notebook reads capped-cylinder fits directly. There is no
    neural-network good-fit score for this model. Selection instead follows the
    fitted-score and geometry constraints in `parameter_stat.py`.
    """)
    return


@app.cell(hide_code=True)
def _(DEFAULT_OUTPUT_DIR, DEFAULT_RESULT_DIR, fire, mo):
    app_mode = mo.app_meta().mode

    def cli(
        result_dir=str(DEFAULT_RESULT_DIR),
        output_dir=str(DEFAULT_OUTPUT_DIR),
        run_type=None,
    ):
        """Generate figures for one run; omit run_type to use the first run."""
        return dict(
            result_dir=result_dir, output_dir=output_dir, run_type=run_type,
        )

    if app_mode == "script":
        cli_config = fire.Fire(cli)
    else:
        cli_config = None
    return app_mode, cli_config


@app.cell(hide_code=True)
def _(DEFAULT_OUTPUT_DIR, DEFAULT_RESULT_DIR, app_mode, mo):
    result_dir_ui = mo.ui.text(value=str(DEFAULT_RESULT_DIR), label="Result directory", full_width=True)
    # Kept as a hidden compatibility value so an already-running marimo session
    # can hot-reload from the older cell graph without a NameError. Browser mode
    # never reads it and never writes figures.
    output_dir_ui = mo.ui.text(value=str(DEFAULT_OUTPUT_DIR))
    run_ui = mo.ui.text(value="", label="Run number (blank selects first available run)")
    analyze_ui = mo.ui.run_button(label="Load and analyze")
    controls = mo.vstack([
        result_dir_ui, run_ui, analyze_ui,
    ])
    controls if app_mode != "script" else None
    return analyze_ui, result_dir_ui, run_ui


@app.cell
def _(
    DEFAULT_OUTPUT_DIR,
    analyze_ui,
    app_mode,
    cli_config,
    mo,
    result_dir_ui,
    run_ui,
):
    if app_mode == "script":
        config = cli_config
    else:
        mo.stop(not analyze_ui.value, mo.md("Set the inputs, then click **Load and analyze**."))
        config = dict(
            result_dir=result_dir_ui.value,
            # Browser plots are in-memory; only script mode uses output_dir.
            output_dir=str(DEFAULT_OUTPUT_DIR),
            run_type=run_ui.value or None,
        )
    return (config,)


@app.cell
def _(Path, config, logger):
    # Stage 1: locate exactly one capped-cylinder result.
    result_dir = Path(config["result_dir"]).expanduser().resolve()
    candidates = sorted(result_dir.glob("r*/result.parquet"))
    if config["run_type"] is not None:
        run_name = f"r{int(config['run_type']):04d}"
        candidates = [path for path in candidates if path.parent.name == run_name]
    if not candidates:
        raise FileNotFoundError(f"No matching result.parquet in {result_dir}")
    result_path = candidates[0]
    run_name = result_path.parent.name
    logger.info("Using {}", result_path)
    return result_path, run_name


@app.cell
def _(pl, result_path):
    # Stage 2: load all fits; model-specific cuts are shown in proc_mca above.
    raw_fits = pl.read_parquet(result_path)
    if raw_fits.is_empty():
        raise ValueError("The result parquet is empty")
    return (raw_fits,)


@app.cell
def _(pl, proc_mca, raw_fits):
    # Stage 3: decode fitted structures and derive physical dimensions.
    derived_fits = proc_mca(raw_fits)
    selected_fits = derived_fits
    if selected_fits.is_empty():
        raise ValueError("No rows remain after the capped-cylinder fit/model cuts")
    selection_summary = pl.DataFrame({
        "stage": ["result rows", "rows after fit/model cuts"],
        "rows": [raw_fits.height, selected_fits.height],
    })
    return selected_fits, selection_summary


@app.cell(hide_code=True)
def _(mo, run_name, selection_summary):
    mo.vstack([mo.md(f"## Selection audit — `{run_name}`"), mo.ui.table(selection_summary, selection=None)])
    return


@app.cell
def _(MetaInfo, hits, selected_fits):
    # Stage 4: verify that all selected hits share one experimental metadata record.
    constant_metadata = {
        key: values[0]
        for key, values in hits.join(selected_fits.select("hitId").lazy(), on="hitId").collect().to_dict().items()
        if values[0] is not None and (values[0] == values).all()
    }
    meta_info = MetaInfo.model_validate(constant_metadata)
    return (meta_info,)


@app.cell
def _(Path, app_mode, config, plt, run_name):
    # In browser modes plots remain live; script mode receives file paths.
    run_output_dir = Path(config["output_dir"]).expanduser().resolve() / run_name
    if app_mode == "script":
        (run_output_dir / "data").mkdir(exist_ok=True, parents=True)

    def plot_target(stem):
        if app_mode == "script":
            return run_output_dir / f"{stem}.png"
        figure, axes = plt.subplots(figsize=(6, 5))
        return axes

    def data_target(stem):
        return run_output_dir / "data" / f"{stem}.h5" if app_mode == "script" else None

    return data_target, plot_target, run_output_dir


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Beam-position diagnostic

    The fitted beam drift should form a compact distribution without clipping at the search boundary.
    """)
    return


@app.cell
def _(data_target, meta_info, para2d_dist, pl, plot_target, selected_fits):
    # The struct field is an Array-valued Series. Extracting that Series before
    # converting avoids the object dtype produced by DataFrame.to_numpy().
    drift = (
        selected_fits.select(pl.col.best_params.sh.get("beam_drift"))
        .to_series()
        .to_numpy()
        * 2
    )
    drift_plot = plot_target("drift")
    para2d_dist(drift[:, 0], drift[:, 1], meta_info=meta_info, output=drift_plot,
                xlabel="x (px)", ylabel="y (px)", binned_kargs={"bins": 100, "range": [[-10, 10], [-10, 10]]},
                imshow_kargs={"cmap": "Blues", "aspect": "equal"}, data_output=data_target("drift"))
    drift_plot.figure if hasattr(drift_plot, "figure") else None
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Shape correlations

    These plots expose the geometry and volume cuts before introducing time dependence.
    """)
    return


@app.cell
def _(data_target, meta_info, para2d_dist, plot_target, selected_fits):
    shape_plot = plot_target("length_vs_diameter")
    para2d_dist(selected_fits["diameter"].to_numpy(), selected_fits["l_total"].to_numpy(),
                meta_info=meta_info, output=shape_plot, xlabel="diameter / nm", ylabel="total length / nm",
                binned_kargs={"bins": 100, "range": [[0, 100], [0, 100]]},
                imshow_kargs={"cmap": "Blues", "aspect": "equal"}, data_output=data_target("length_vs_diameter"))
    shape_plot.figure if hasattr(shape_plot, "figure") else None
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Geometry versus pump–probe delay

    The 2D histograms are normalized within each time slice, emphasizing distribution-shape changes rather than hit-rate changes.
    """)
    return


@app.cell
def _(data_target, meta_info, para_vs_t, pl, plot_target, selected_fits):
    diameter_plot = plot_target("diameter_vs_time")
    para_vs_t(selected_fits.filter(pl.col.diameter < 25, pl.col.diameter>16), meta_info=meta_info, output=diameter_plot, parameter=pl.col.diameter,
              ylabel="diameter / nm", gaussian_sigma=0.2, binned_kargs={"bins": (80, 120)},
              data_output=data_target("diameter_vs_time"))
    diameter_plot.figure if hasattr(diameter_plot, "figure") else None
    return


@app.cell
def _(data_target, meta_info, para_vs_t, pl, plot_target, selected_fits):
    volume_plot = plot_target("volume_vs_time")
    para_vs_t(selected_fits.filter(pl.col.volume < 4e4), meta_info=meta_info, output=volume_plot,
              parameter=pl.col.volume, ylabel="capped-cylinder volume / nm³", data_output=data_target("volume_vs_time"))
    volume_plot.figure if hasattr(volume_plot, "figure") else None
    return


@app.cell
def _(data_target, meta_info, mo, para_vs_t, pl, plot_target, selected_fits):
    # Stage 5: compare each fitted size descriptor with the same time analysis.
    geometry_specs = [
        ("cap_diameter_vs_time", pl.col.dcap, r"$d_\mathrm{cap}$ / nm"),
        ("cylinder_length_vs_time", pl.col.cl, r"$\ell_\mathrm{cylinder}$ / nm"),
        ("total_length_vs_time", pl.col.l_total, r"$\ell_\mathrm{total}$ / nm"),
        ("surface_area_vs_time", pl.col.area, "capped-cylinder area / nm²"),
        ("aspect_ratio_vs_time", pl.col.doverl, r"$d/\ell_\mathrm{total}$"),
        ("inverse_aspect_ratio_vs_time", pl.col.loverd, r"$\ell_\mathrm{total}/d$"),
    ]
    geometry_figures = []
    for _stem, _parameter, _label in geometry_specs:
        _target = plot_target(_stem)
        para_vs_t(selected_fits, meta_info=meta_info, output=_target, parameter=_parameter,
                  ylabel=_label, data_output=data_target(_stem))
        if hasattr(_target, "figure"):
            geometry_figures.append(_target.figure)
    mo.vstack(geometry_figures)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Cylinder orientation

    The capped-cylinder axis is the rotated model z-axis. These panels show its
    angle to each laboratory axis as a function of pump–probe delay.
    """)
    return


@app.cell
def _(data_target, meta_info, mo, np, para_vs_t, plot_target, selected_fits):
    orientation_figures = []
    for _axis in ("x", "y", "z"):
        _stem = f"angle_{_axis}_vs_time"
        _target = plot_target(_stem)
        para_vs_t(
            selected_fits,
            meta_info=meta_info,
            output=_target,
            parameter=lambda _frames, _axis=_axis: np.rad2deg(
                _frames[f"angle_{_axis}_rad"].to_numpy()
            ),
            ylabel=rf"$\theta(\mathbf{{{_axis}}}, \mathrm{{cylinder}})$ / degree",
            data_output=data_target(_stem),
        )
        if hasattr(_target, "figure"):
            orientation_figures.append(_target.figure)
    mo.vstack(orientation_figures)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Scattering-model parameters

    These panels separate the fitted nuisance background from the ellipsoid
    intensity and volume parameters.
    """)
    return


@app.cell
def _(data_target, meta_info, mo, para_vs_t, pl, plot_target, selected_fits):
    scattering_specs = [
        ("background_vs_time", selected_fits, pl.col.best_params.sh.get("background"), "background", None),
        ("ellipsoid_intensity_vs_time", selected_fits, pl.col.ellipsoid_intensity, "ellipsoid intensity", None),
        ("ellipsoid_volume_vs_time", selected_fits.filter(pl.col.ellipsoid_vol < 1e7), pl.col.ellipsoid_vol, "ellipsoid volume / nm³", None),
    ]
    scattering_figures = []
    for _stem, _frames, _parameter, _label, _callback in scattering_specs:
        _target = plot_target(_stem)
        para_vs_t(_frames, meta_info=meta_info, output=_target, parameter=_parameter,
                  ylabel=_label, callback=_callback, data_output=data_target(_stem))
        if hasattr(_target, "figure"):
            scattering_figures.append(_target.figure)
    mo.vstack(scattering_figures)
    return


@app.cell
def _(app_mode, mo, run_output_dir):
    mo.callout(f"Figures written to `{run_output_dir}`", kind="success") if app_mode == "script" else None
    return


if __name__ == "__main__":
    app.run()
