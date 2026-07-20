"""Explore condition-dependent pattern populations in the CLCC t-SNE map.

Run directly with ``uv run apps/clcc_condition_distribution.py`` to export the
default pump-state comparison, or use ``uv run marimo edit`` for interaction.
"""

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")

with app.setup(hide_code=True):
    import os
    from pathlib import Path

    import fire
    import marimo as mo
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm
    import numpy as np
    import polars as pl
    from scipy.ndimage import gaussian_filter

    from spb_pipeline.analysis.clcc_conditions import (
        add_condition_label,
        condition_spatial_statistics,
        load_conditioned_tsne,
    )
    from spb_pipeline.config import load_config

    CONFIG_PATH = Path(__file__).parents[1] / "configs" / "current.toml"
    PIPELINE_CONFIG = load_config(CONFIG_PATH)
    DEFAULT_WORKFLOW = "au_bipyramids_30_100_det_v3_realspace"
    GROUPINGS = {
        "Pump state": "pump",
        "Delay": "delay",
        "Fluence": "fluence",
        "Pump × delay": "pump,delay",
        "Pump × fluence": "pump,fluence",
        "Pump × delay × fluence": "pump,delay,fluence",
    }
    METRICS = {
        "2D histogram count (log color scale)": "count",
        "Within-condition 2D density (%)": "within_condition_ratio",
        "Log₂ spatial enrichment": "log2_enrichment",
        "Spatial standardized residual": "standardized_residual",
    }


@app.function(hide_code=True)
def complete_clcc_iterations(workflow_label: str):
    root = PIPELINE_CONFIG.reconstruction_dir / "clcc_emc2d" / workflow_label
    paths = [
        path
        for path in sorted(root.glob("iter[0-9][0-9][0-9][0-9]"))
        if (path / "loglikeli" / "cl.h5").is_file()
        and (path / "max_loglikeli.parquet").is_file()
    ]
    if not paths:
        raise FileNotFoundError(f"No complete CLCC iterations in {root}")
    return paths


@app.function(hide_code=True)
def histogram_arrays(populations, selected_conditions, metric, smoothing_sigma):
    bins = int(populations["bin_x"].max()) + 1
    x_edges = np.linspace(
        populations["x_left"].min(), populations["x_right"].max(), bins + 1
    )
    y_edges = np.linspace(
        populations["y_bottom"].min(), populations["y_top"].max(), bins + 1
    )
    all_counts = np.zeros((bins, bins), dtype=float)
    condition_counts = {}
    residuals = {}
    for condition in selected_conditions:
        subset = populations.filter(pl.col("condition") == condition)
        count_grid = np.zeros((bins, bins), dtype=float)
        residual_grid = np.zeros((bins, bins), dtype=float)
        count_grid[subset["bin_x"], subset["bin_y"]] = subset["count"]
        residual_grid[subset["bin_x"], subset["bin_y"]] = subset[
            "standardized_residual"
        ]
        condition_counts[condition] = count_grid
        residuals[condition] = residual_grid
        all_counts += count_grid
    # The overall density must include conditions not selected for display.
    overall = np.zeros((bins, bins), dtype=float)
    first_condition = populations["condition"][0]
    overall_rows = populations.filter(pl.col("condition") == first_condition)
    overall[overall_rows["bin_x"], overall_rows["bin_y"]] = (
        overall_rows["overall_ratio"].to_numpy()
    )
    occupied = overall > 0
    smooth_overall = gaussian_filter(overall, smoothing_sigma)
    display = {}
    for condition in selected_conditions:
        raw = condition_counts[condition]
        smooth = gaussian_filter(raw, smoothing_sigma)
        if metric == "count":
            values = np.log1p(smooth)
        elif metric == "within_condition_ratio":
            values = smooth / smooth.sum() * 100
        elif metric == "log2_enrichment":
            conditional = (smooth + 0.5) / (smooth.sum() + 0.5 * occupied.sum())
            baseline = (smooth_overall + 0.5 / max(1, len(selected_conditions)))
            baseline /= baseline.sum()
            values = np.log2(conditional / baseline)
        else:
            values = gaussian_filter(residuals[condition], smoothing_sigma)
        support = gaussian_filter(occupied.astype(float), smoothing_sigma) > 1e-4
        display[condition] = np.ma.masked_where(~support, values)
    return display, x_edges, y_edges


@app.function(hide_code=True)
def histogram_figure(
    populations, selected_conditions, metric, smoothing_sigma
):
    selected = populations.filter(pl.col("condition").is_in(selected_conditions))
    conditions = selected["condition"].unique().sort().to_list()
    if not conditions:
        raise ValueError("Select at least one condition")
    columns = min(3, len(conditions))
    rows = int(np.ceil(len(conditions) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(5.2 * columns, 4.6 * rows),
        squeeze=False,
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    display, x_edges, y_edges = histogram_arrays(
        populations, conditions, metric, smoothing_sigma
    )
    values = np.concatenate([display[condition].compressed() for condition in conditions])
    if metric == "count":
        color_label = "log(1 + pattern count)"
        norm = Normalize(vmin=0, vmax=max(1.0, float(values.max())))
        cmap = "viridis"
    elif metric == "within_condition_ratio":
        color_label = "condition density per t-SNE bin (%)"
        norm = Normalize(vmin=0, vmax=max(1e-9, float(np.quantile(values, 0.99))))
        cmap = "viridis"
    else:
        color_label = (
            "log₂ enrichment" if metric == "log2_enrichment" else "standardized residual"
        )
        limit = max(1.0, float(np.quantile(np.abs(values), 0.98)))
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        cmap = "coolwarm"

    last_scatter = None
    for axis, condition in zip(axes.flat, conditions, strict=False):
        condition_data = selected.filter(pl.col("condition") == condition)
        last_scatter = axis.pcolormesh(
            x_edges,
            y_edges,
            display[condition].T,
            cmap=cmap,
            norm=norm,
            shading="flat",
        )
        axis.set(
            title=f"{condition}\n{int(condition_data['condition_frames'][0]):,} patterns",
            xlabel="t-SNE 1",
            ylabel="t-SNE 2",
        )
        axis.set_aspect("equal", adjustable="box")
    for axis in axes.flat[len(conditions) :]:
        axis.set_visible(False)
    if last_scatter is not None:
        figure.colorbar(last_scatter, ax=list(axes.flat[: len(conditions)]), label=color_label)
    figure.suptitle("Condition-dependent pattern populations in CLCC model space")
    return figure


@app.function(hide_code=True)
def hotspot_difference_figure(populations, reference, comparison, smoothing_sigma):
    display, x_edges, y_edges = histogram_arrays(
        populations, [reference, comparison], "within_condition_ratio", smoothing_sigma
    )
    difference = display[comparison] - display[reference]
    limit = max(1e-6, float(np.quantile(np.abs(difference.compressed()), 0.99)))
    figure, axis = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    image = axis.pcolormesh(
        x_edges,
        y_edges,
        difference.T,
        cmap="coolwarm",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
        shading="flat",
    )
    figure.colorbar(image, ax=axis, label="normalized density change (percentage points)")
    axis.set(
        title=f"Hotspot change: {comparison} minus {reference}",
        xlabel="t-SNE 1",
        ylabel="t-SNE 2",
        aspect="equal",
    )
    return figure


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # CLCC t-SNE population distributions by experimental condition

    Every panel is a 2D histogram of assigned diffraction patterns using the
    same t-SNE bin edges. Choose whether color shows absolute counts, normalized
    density within each condition, enrichment relative to the complete selected
    dataset, or a standardized spatial contingency-table residual. Gaussian
    smoothing is visual only; all statistics use unsmoothed bin counts.

    **Interpretation:** the chi-square p-value tests whether frame counts and
    model assignments are independent. With many frames it can become tiny for
    weak effects, so inspect Cramér's V and the spatial maps as well. Frames from
    the same run are not statistically independent; this notebook is a
    screening diagnostic, not by itself proof of a pump-induced response.
    """)
    return


@app.cell(hide_code=True)
def _():
    app_mode = mo.app_meta().mode

    def cli(
        workflow_label=DEFAULT_WORKFLOW,
        iteration=-1,
        dimensions="pump",
        include_unknown=False,
        minimum_condition_frames=100,
        spatial_bins=32,
        smoothing_sigma=1.0,
        output_dir=None,
    ):
        return dict(
            workflow_label=workflow_label,
            iteration=int(iteration),
            dimensions=dimensions,
            include_unknown=bool(include_unknown),
            minimum_condition_frames=int(minimum_condition_frames),
            spatial_bins=int(spatial_bins),
            smoothing_sigma=float(smoothing_sigma),
            output_dir=output_dir,
        )

    cli_config = fire.Fire(cli) if app_mode == "script" else None
    return app_mode, cli_config


@app.cell(hide_code=True)
def _(app_mode):
    workflow_ui = mo.ui.text(
        value=DEFAULT_WORKFLOW, label="CLCC workflow label", full_width=True
    )
    available_iterations = complete_clcc_iterations(DEFAULT_WORKFLOW)
    iteration_ui = mo.ui.dropdown(
        {path.name: int(path.name[-4:]) for path in available_iterations},
        value=available_iterations[-1].name,
        label="Complete iteration",
    )
    grouping_ui = mo.ui.dropdown(
        GROUPINGS, value="Pump state", label="Condition grouping"
    )
    unknown_ui = mo.ui.checkbox(value=False, label="Include unknown condition values")
    minimum_ui = mo.ui.number(
        start=1,
        stop=1_000_000,
        step=50,
        value=100,
        label="Minimum patterns per condition",
    )
    bins_ui = mo.ui.slider(
        start=10, stop=80, step=2, value=32, label="2D histogram bins per axis"
    )
    smoothing_ui = mo.ui.slider(
        start=0.0,
        stop=3.0,
        step=0.25,
        value=1.0,
        label="Visual Gaussian smoothing σ (bins)",
    )
    load_ui = mo.ui.run_button(label="Load condition analysis")
    mo.vstack(
        [
            workflow_ui,
            iteration_ui,
            grouping_ui,
            unknown_ui,
            minimum_ui,
            bins_ui,
            smoothing_ui,
            load_ui,
        ]
    ) if app_mode != "script" else None
    return (
        bins_ui,
        grouping_ui,
        iteration_ui,
        load_ui,
        minimum_ui,
        smoothing_ui,
        unknown_ui,
        workflow_ui,
    )


@app.cell
def _(
    app_mode,
    bins_ui,
    cli_config,
    grouping_ui,
    iteration_ui,
    load_ui,
    minimum_ui,
    smoothing_ui,
    unknown_ui,
    workflow_ui,
):
    if app_mode == "script":
        analysis_config = cli_config
    else:
        mo.stop(not load_ui.value, mo.md("Choose settings and click **Load condition analysis**."))
        analysis_config = dict(
            workflow_label=workflow_ui.value,
            iteration=int(iteration_ui.value),
            dimensions=grouping_ui.value,
            include_unknown=unknown_ui.value,
            minimum_condition_frames=int(minimum_ui.value),
            spatial_bins=int(bins_ui.value),
            smoothing_sigma=float(smoothing_ui.value),
            output_dir=None,
        )
    completed_paths = complete_clcc_iterations(analysis_config["workflow_label"])
    if analysis_config["iteration"] < 0:
        iteration_dir = completed_paths[-1]
    else:
        iteration_dir = (
            PIPELINE_CONFIG.reconstruction_dir
            / "clcc_emc2d"
            / analysis_config["workflow_label"]
            / f"iter{analysis_config['iteration']:04d}"
        )
        if iteration_dir not in completed_paths:
            raise FileNotFoundError(f"Iteration is not complete: {iteration_dir}")
    dimensions = tuple(part.strip() for part in analysis_config["dimensions"].split(","))
    return analysis_config, dimensions, iteration_dir


@app.cell
def _(analysis_config, dimensions, iteration_dir):
    joined_patterns = load_conditioned_tsne(
        iteration_dir,
        PIPELINE_CONFIG.metadata_dir,
        PIPELINE_CONFIG.run_database_path,
    )
    labeled_patterns = add_condition_label(
        joined_patterns,
        dimensions,
        include_unknown=analysis_config["include_unknown"],
    )
    condition_totals = (
        labeled_patterns.group_by("condition")
        .len(name="patterns")
        .sort("condition")
    )
    retained_conditions = condition_totals.filter(
        pl.col("patterns") >= analysis_config["minimum_condition_frames"]
    )["condition"].to_list()
    analyzed_patterns = labeled_patterns.filter(
        pl.col("condition").is_in(retained_conditions)
    )
    populations, global_test = condition_spatial_statistics(
        analyzed_patterns, bins=analysis_config["spatial_bins"]
    )
    return condition_totals, global_test, joined_patterns, populations


@app.cell(hide_code=True)
def _(condition_totals, global_test, iteration_dir, joined_patterns):
    test_row = global_test.row(0, named=True)
    mo.vstack(
        [
            mo.md(
                f"""## Coverage and global comparison

                - Iteration: `{iteration_dir.name}`
                - CLCC-assigned patterns: **{joined_patterns.height:,}**
                - Conditions compared: **{test_row['conditions']}**
                - Occupied 2D bins: **{test_row['occupied_spatial_bins']}** of
                  **{test_row['spatial_bins_per_axis']}²**
                - χ²({test_row['degrees_of_freedom']:,}) = **{test_row['chi2']:,.1f}**,
                p = **{test_row['p_value']:.3g}**, Cramér's V = **{test_row['cramer_v']:.4f}**
                """
            ),
            mo.md("### Available condition sizes"),
            condition_totals,
        ]
    )
    return


@app.cell(hide_code=True)
def _(app_mode, populations):
    all_conditions = populations["condition"].unique().sort().to_list()
    condition_ui = mo.ui.multiselect(
        options=all_conditions,
        value=all_conditions[: min(6, len(all_conditions))],
        label="Conditions shown (up to six is easiest to compare)",
        full_width=True,
    )
    metric_ui = mo.ui.dropdown(
        METRICS,
        value="Within-condition 2D density (%)",
        label="Map color",
    )
    mo.vstack([condition_ui, metric_ui]) if app_mode != "script" else None
    return all_conditions, condition_ui, metric_ui


@app.cell(hide_code=True)
def _(
    all_conditions,
    analysis_config,
    app_mode,
    condition_ui,
    metric_ui,
    populations,
):
    displayed_conditions = (
        all_conditions[: min(6, len(all_conditions))]
        if app_mode == "script"
        else condition_ui.value
    )
    displayed_metric = "within_condition_ratio" if app_mode == "script" else metric_ui.value
    distribution_figure = histogram_figure(
        populations,
        displayed_conditions,
        displayed_metric,
        analysis_config["smoothing_sigma"],
    )
    distribution_figure
    return (displayed_conditions,)


@app.cell(hide_code=True)
def _(all_conditions, app_mode):
    reference_ui = mo.ui.dropdown(
        options=all_conditions,
        value=all_conditions[0],
        label="Hotspot reference condition",
    )
    comparison_ui = mo.ui.dropdown(
        options=all_conditions,
        value=all_conditions[min(1, len(all_conditions) - 1)],
        label="Hotspot comparison condition",
    )
    mo.hstack([reference_ui, comparison_ui]) if app_mode != "script" else None
    return comparison_ui, reference_ui


@app.cell(hide_code=True)
def _(
    all_conditions,
    analysis_config,
    app_mode,
    comparison_ui,
    populations,
    reference_ui,
):
    hotspot_reference = all_conditions[0] if app_mode == "script" else reference_ui.value
    hotspot_comparison = (
        all_conditions[min(1, len(all_conditions) - 1)]
        if app_mode == "script"
        else comparison_ui.value
    )
    mo.stop(
        hotspot_reference == hotspot_comparison,
        mo.md("Choose two different conditions for the hotspot-change map."),
    )
    hotspot_figure = hotspot_difference_figure(
        populations,
        hotspot_reference,
        hotspot_comparison,
        analysis_config["smoothing_sigma"],
    )
    mo.vstack(
        [
            mo.md(
                "## Direct hotspot change\n"
                "The map shows comparison minus reference after normalizing each 2D histogram to 100%."
            ),
            hotspot_figure,
        ]
    )
    return hotspot_comparison, hotspot_reference


@app.cell(hide_code=True)
def _(populations):
    strongest_differences = (
        populations.with_columns(
            absolute_residual=pl.col("standardized_residual").abs()
        )
        .sort("absolute_residual", descending=True)
        .select(
            "condition",
            "bin_x",
            "bin_y",
            "x_left",
            "x_right",
            "y_bottom",
            "y_top",
            "count",
            "expected_count",
            "within_condition_ratio",
            "log2_enrichment",
            "standardized_residual",
        )
        .head(40)
    )
    mo.vstack(
        [
            mo.md(
                "## Strongest local differences\n"
                "Positive residuals are overrepresented; negative residuals are underrepresented."
            ),
            strongest_differences,
        ]
    )
    return (strongest_differences,)


@app.cell(hide_code=True)
def _(
    analysis_config,
    app_mode,
    condition_totals,
    dimensions,
    displayed_conditions,
    global_test,
    hotspot_comparison,
    hotspot_reference,
    iteration_dir,
    populations,
    strongest_differences,
):
    if app_mode == "script":
        output_dir = Path(
            analysis_config["output_dir"]
            or iteration_dir / "condition_distribution" / "_".join(dimensions)
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        populations.write_parquet(output_dir / "condition_spatial_populations.parquet")
        global_test.write_csv(output_dir / "global_spatial_contingency_test.csv")
        condition_totals.write_csv(output_dir / "condition_totals.csv")
        strongest_differences.write_csv(output_dir / "strongest_local_differences.csv")
        for metric_name in METRICS.values():
            export_figure = histogram_figure(
                populations,
                displayed_conditions,
                metric_name,
                analysis_config["smoothing_sigma"],
            )
            export_figure.savefig(
                output_dir / f"tsne_hist2d_{metric_name}.png",
                dpi=180,
                bbox_inches="tight",
            )
            plt.close(export_figure)
        export_hotspot = hotspot_difference_figure(
            populations,
            hotspot_reference,
            hotspot_comparison,
            analysis_config["smoothing_sigma"],
        )
        export_hotspot.savefig(
            output_dir / "tsne_hist2d_hotspot_change.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(export_hotspot)
        print(f"Analyzed {global_test['patterns'][0]:,} patterns")
        print(f"Wrote CLCC condition analysis to {output_dir}")
    return


if __name__ == "__main__":
    app.run()
