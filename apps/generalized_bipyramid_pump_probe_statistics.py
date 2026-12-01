import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")

with app.setup(hide_code=True):
    import os
    from pathlib import Path

    import fire
    import marimo as mo
    import matplotlib
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    from spb_pipeline.analysis.pump_probe import (
        PARAMETERS,
        add_good_photon_counts,
        bright_fraction_coverage,
        condition_coverage,
        enrich_fits,
        select_bright_patterns,
        summarize_condition_effects,
        summarize_run_states,
        within_run_effects,
    )
    from spb_pipeline.config import load_config

    PIPELINE_CONFIG = load_config(
        os.environ.get("SPB_PIPELINE_CONFIG", "configs/current.toml")
    )
    DEFAULT_WORKDIR = (
        PIPELINE_CONFIG.fitting_dir / "au_bipyramids_selected_generalized_s4"
    )
    DEFAULT_METADATA_DIR = PIPELINE_CONFIG.metadata_dir
    DEFAULT_RUN_DATABASE = PIPELINE_CONFIG.run_database_path
    DEFAULT_OUTPUT_DIR = DEFAULT_WORKDIR / "pump_probe_bright_statistics"
    DEFAULT_MIN_GOOD_PHOTONS = 4000
    CORE_PARAMETERS = (
        "length_nm",
        "diameter_nm",
        "abs_bend_deg",
        "abs_twist_deg",
        "corner_truncation",
        "volume_nm3",
        "max_score",
    )


@app.function(hide_code=True)
def parameter_axis_label(parameter: str) -> str:
    label, unit = PARAMETERS[parameter]
    return f"{label} ({unit})" if unit else label


@app.function(hide_code=True)
def state_by_delay_figure(run_states: pl.DataFrame, parameter: str):
    """Show run-level ON/OFF medians, stratified by fluence."""
    values = run_states.filter(pl.col("parameter") == parameter)
    fluences = values["laser_fluence_mj_cm2"].drop_nulls().unique().sort().to_list()
    figure, axes = plt.subplots(
        len(fluences), 1, figsize=(10, 3.5 * len(fluences)), squeeze=False,
        constrained_layout=True,
    )
    colors = {False: "#2878b5", True: "#d64f3f"}
    labels = {False: "pump OFF", True: "pump ON"}
    for axis, fluence in zip(axes[:, 0], fluences, strict=True):
        subset = values.filter(pl.col("laser_fluence_mj_cm2") == fluence)
        for state in (False, True):
            state_data = subset.filter(pl.col("pump_laser_on") == state)
            axis.scatter(
                state_data["delay_ps"], state_data["median"], s=20,
                alpha=0.35, color=colors[state], label=f"{labels[state]}: run median",
            )
            summary = (
                state_data.group_by("delay_ps")
                .agg(
                    median=pl.col("median").median(),
                    q25=pl.col("median").quantile(0.25),
                    q75=pl.col("median").quantile(0.75),
                )
                .sort("delay_ps")
            )
            axis.plot(
                summary["delay_ps"], summary["median"], "o-", ms=4,
                color=colors[state], label=f"{labels[state]}: across-run median",
            )
            axis.fill_between(
                summary["delay_ps"], summary["q25"], summary["q75"],
                color=colors[state], alpha=0.12,
            )
        axis.set_xscale("log")
        axis.set(
            xlabel="Delay (ps)", ylabel=parameter_axis_label(parameter),
            title=f"{fluence:g} mJ/cm²",
        )
        axis.grid(alpha=0.2)
        axis.legend(frameon=False, ncol=2, fontsize=8)
    figure.suptitle("Pulse-state comparison; each point is one run median")
    return figure


@app.function(hide_code=True)
def effect_by_delay_figure(effects: pl.DataFrame, parameter: str):
    """Plot paired within-run ON-minus-OFF effects by condition."""
    values = effects.filter(pl.col("parameter") == parameter)
    fluences = values["laser_fluence_mj_cm2"].drop_nulls().unique().sort().to_list()
    figure, axes = plt.subplots(
        len(fluences), 1, figsize=(10, 3.2 * len(fluences)), squeeze=False,
        constrained_layout=True,
    )
    for axis, fluence in zip(axes[:, 0], fluences, strict=True):
        subset = values.filter(pl.col("laser_fluence_mj_cm2") == fluence)
        axis.scatter(
            subset["delay_ps"], subset["delta_on_minus_off"],
            c=subset["run"], cmap="viridis", s=28, alpha=0.75,
            label="individual run",
        )
        summary = (
            subset.group_by("delay_ps")
            .agg(median=pl.col("delta_on_minus_off").median())
            .sort("delay_ps")
        )
        axis.plot(
            summary["delay_ps"], summary["median"], "ko-", ms=4,
            label="median across runs",
        )
        axis.axhline(0, color="0.35", linestyle="--", linewidth=1)
        axis.set_xscale("log")
        axis.set(
            xlabel="Delay (ps)",
            ylabel=f"ON − OFF {parameter_axis_label(parameter)}",
            title=f"{fluence:g} mJ/cm²",
        )
        axis.grid(alpha=0.2)
        axis.legend(frameon=False, fontsize=8)
    figure.suptitle("Within-run pump effect (run is the independent unit)")
    return figure


@app.function(hide_code=True)
def condition_distribution_figure(
    enriched: pl.DataFrame, parameter: str, fluence: float, delay: float
):
    """Compare frame distributions at one condition as a diagnostic."""
    subset = enriched.filter(
        pl.col("laser_fluence_mj_cm2") == fluence,
        pl.col("delay_ps") == delay,
        pl.col("pump_laser_on").is_not_null(),
    )
    figure, axis = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    all_values = subset[parameter].to_numpy()
    if len(all_values):
        lower, upper = np.quantile(all_values, (0.005, 0.995))
        bins = np.linspace(lower, upper, 55)
        for state, color, label in (
            (False, "#2878b5", "pump OFF"),
            (True, "#d64f3f", "pump ON"),
        ):
            values = subset.filter(pl.col("pump_laser_on") == state)[parameter].to_numpy()
            axis.hist(values, bins=bins, density=True, histtype="step", lw=2,
                      color=color, label=f"{label} (n={len(values):,})")
    axis.set(
        xlabel=parameter_axis_label(parameter), ylabel="probability density",
        title=f"{fluence:g} mJ/cm², {delay:g} ps — frame-level diagnostic",
    )
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    return figure


@app.function(hide_code=True)
def brightness_figure(data: pl.DataFrame, threshold: int):
    counts = data["good_photon_count"].to_numpy()
    upper = float(np.quantile(counts, 0.99))
    bins = np.geomspace(max(1, int(counts.min())), upper, 80)
    figure, axis = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    axis.hist(counts, bins=bins, color="#2878b5", alpha=0.85)
    axis.axvline(threshold, color="#d64f3f", linewidth=2,
                 label=f"bright: > {threshold:,} good-pixel photons")
    axis.set(xscale="log", yscale="log", xlabel="Good-pixel photon count",
             ylabel="selected fitted frames", title="Brightness selection")
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    return figure


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Bright generalized-bipyramid fits: pump-state and delay analysis

    This analysis counts photons only on pixels marked `GOOD` in the v3 bin4
    detector and retains bright patterns above a reviewable threshold. It then
    joins each retained MCMC fit to the authoritative pulse-level
    `pump_laser_on` label in its VDS metadata and to typed delay and fluence
    columns from the centralized run/sample Parquet database.

    The primary comparison is **within each run**: the median fitted parameter
    on scheduled pump-on pulses minus the median on pump-off pulses. This keeps
    sample, delay, fluence, acquisition period, and most run-level conditions
    fixed. Each run—not each diffraction frame—is treated as the independent
    unit. Frame-level histograms are included only as diagnostics. The default
    strict threshold, `good_photon_count > 4000`, follows the prior beamtime's
    fitting-statistics convention.

    These are scheduled laser states. They do not prove pulse delivery at the
    sample, and associations in a hit-selected/fitted subset are not by
    themselves causal pump responses.
    """)
    return


@app.cell(hide_code=True)
def _():
    app_mode = mo.app_meta().mode

    def cli(
        workdir=str(DEFAULT_WORKDIR), metadata_dir=str(DEFAULT_METADATA_DIR),
        run_database=str(DEFAULT_RUN_DATABASE), output_dir=None,
        min_good_photon_count=DEFAULT_MIN_GOOD_PHOTONS,
    ):
        return dict(
            workdir=workdir, metadata_dir=metadata_dir, run_database=run_database,
            output_dir=output_dir or str(Path(workdir) / "pump_probe_bright_statistics"),
            min_good_photon_count=min_good_photon_count,
        )

    cli_config = fire.Fire(cli) if app_mode == "script" else None
    return app_mode, cli_config


@app.cell(hide_code=True)
def _(app_mode):
    workdir_ui = mo.ui.text(value=str(DEFAULT_WORKDIR), label="MCMC work directory", full_width=True)
    metadata_ui = mo.ui.text(value=str(DEFAULT_METADATA_DIR), label="VDS metadata directory", full_width=True)
    run_database_ui = mo.ui.text(
        value=str(DEFAULT_RUN_DATABASE), label="run sample database", full_width=True
    )
    brightness_ui = mo.ui.number(
        start=0, stop=1_000_000, step=100, value=DEFAULT_MIN_GOOD_PHOTONS,
        label="minimum GOOD-pixel photon count (strict >)",
    )
    load_ui = mo.ui.run_button(label="Load pump–probe analysis")
    mo.vstack((workdir_ui, metadata_ui, run_database_ui, brightness_ui, load_ui)) if app_mode != "script" else None
    return brightness_ui, load_ui, metadata_ui, run_database_ui, workdir_ui


@app.cell
def _(app_mode, brightness_ui, cli_config, load_ui, metadata_ui, run_database_ui, workdir_ui):
    if app_mode == "script":
        config = cli_config
    else:
        mo.stop(not load_ui.value, mo.md("Choose paths, then click **Load pump–probe analysis**."))
        config = dict(
            workdir=workdir_ui.value, metadata_dir=metadata_ui.value,
            run_database=run_database_ui.value, output_dir=str(DEFAULT_OUTPUT_DIR),
            min_good_photon_count=int(brightness_ui.value),
        )
    return (config,)


@app.cell
def _(config):
    workdir = Path(config["workdir"]).expanduser().resolve()
    selected_path = workdir / "parameter_statistics" / "selected_fits.parquet"
    chunk_audit_path = workdir / "parameter_statistics" / "chunk_audit.csv"
    if not selected_path.is_file():
        raise FileNotFoundError(
            f"Run generalized_bipyramid_parameter_statistics.py first: {selected_path}"
        )
    selected_fits = add_good_photon_counts(
        pl.read_parquet(selected_path), PIPELINE_CONFIG
    )
    chunk_audit = pl.read_csv(chunk_audit_path)
    all_enriched, join_audit = enrich_fits(
        selected_fits,
        Path(config["metadata_dir"]),
        Path(config["run_database"]),
    )
    threshold = int(config["min_good_photon_count"])
    enriched, brightness_audit = select_bright_patterns(all_enriched, threshold)
    brightness_coverage = bright_fraction_coverage(all_enriched, threshold)
    run_states = summarize_run_states(enriched)
    run_effects = within_run_effects(run_states)
    condition_effects = summarize_condition_effects(run_effects)
    coverage = condition_coverage(enriched)
    return (
        all_enriched, brightness_audit, brightness_coverage, chunk_audit,
        condition_effects, coverage, enriched, join_audit, run_effects,
        run_states, threshold, workdir,
    )


@app.cell(hide_code=True)
def _(brightness_audit, brightness_coverage, chunk_audit, coverage, enriched, join_audit, run_effects, threshold):
    complete = chunk_audit.filter(pl.col("status") == "complete").height
    total = chunk_audit.height
    unknown = enriched.filter(pl.col("pump_laser_on").is_null()).height
    mo.vstack(
        (
            mo.callout(
                f"MCMC chunks complete: **{complete}/{total}**. Retained **{enriched.height:,} bright fits** "
                f"with **good-pixel photons > {threshold:,}**; "
                f"**{unknown:,}** have unknown laser state and are excluded "
                f"from trends. Paired within-run effects: **{run_effects.height:,}** "
                "parameter/run combinations.",
                kind="success" if complete == total else "warn",
            ),
            mo.hstack((mo.ui.table(brightness_audit, selection=None), mo.ui.table(join_audit, selection=None))),
            mo.md("### Bright-selection coverage by delay, fluence, and laser state"),
            mo.ui.table(brightness_coverage, selection=None),
            mo.md("### Bright frames entering the delay statistic"),
            mo.ui.table(coverage, selection=None),
        )
    )
    return


@app.cell(hide_code=True)
def _(all_enriched, threshold):
    brightness_figure(all_enriched, threshold)
    return


@app.cell(hide_code=True)
def _():
    parameter_ui = mo.ui.dropdown(
        options={label: column for column, (label, _unit) in PARAMETERS.items()},
        value="Length", label="fitted parameter",
    )
    parameter_ui
    return (parameter_ui,)


@app.cell(hide_code=True)
def _(parameter_ui, run_states):
    mo.vstack((mo.md("## Pump ON and OFF by delay"), state_by_delay_figure(run_states, parameter_ui.value)))
    return


@app.cell(hide_code=True)
def _(condition_effects, parameter_ui, run_effects):
    parameter_effects = condition_effects.filter(pl.col("parameter") == parameter_ui.value)
    largest = parameter_effects.sort(pl.col("median_delta").abs(), descending=True).head(20)
    mo.vstack(
        (
            mo.md("## Paired within-run effect: ON minus OFF"),
            effect_by_delay_figure(run_effects, parameter_ui.value),
            mo.md(
                "Largest condition-level median shifts (descriptive, not significance tests). "
                "`sign_consistent` means every replicate run at that condition has the same sign."
            ),
            mo.ui.table(largest, selection=None),
        )
    )
    return


@app.cell(hide_code=True)
def _(enriched):
    known = enriched.filter(
        pl.col("delay_ps").is_not_null(), pl.col("pump_laser_on").is_not_null()
    )
    fluences = known["laser_fluence_mj_cm2"].unique().sort().to_list()
    fluence_ui = mo.ui.dropdown(
        options={f"{value:g} mJ/cm²": value for value in fluences},
        value=f"{fluences[0]:g} mJ/cm²", label="fluence",
    )
    fluence_ui
    return fluence_ui, known


@app.cell(hide_code=True)
def _(fluence_ui, known):
    delays = (
        known.filter(pl.col("laser_fluence_mj_cm2") == fluence_ui.value)["delay_ps"]
        .unique().sort().to_list()
    )
    delay_ui = mo.ui.dropdown(
        options={f"{value:g} ps": value for value in delays},
        value=f"{delays[0]:g} ps", label="delay",
    )
    delay_ui
    return (delay_ui,)


@app.cell(hide_code=True)
def _(delay_ui, enriched, fluence_ui, parameter_ui):
    mo.vstack(
        (
            mo.md("## Frame-distribution diagnostic at one condition"),
            condition_distribution_figure(
                enriched, parameter_ui.value, fluence_ui.value, delay_ui.value
            ),
        )
    )
    return


@app.cell(hide_code=True)
def _(
    all_enriched, app_mode, brightness_audit, brightness_coverage, chunk_audit,
    condition_effects, config, coverage, enriched, join_audit, run_effects,
    run_states, threshold,
):
    if app_mode == "script":
        matplotlib.use("Agg", force=True)
        output_dir = Path(config["output_dir"]).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        brightness_plot = brightness_figure(all_enriched, threshold)
        brightness_plot.savefig(output_dir / "brightness_selection.png", dpi=200)
        plt.close(brightness_plot)
        for parameter in CORE_PARAMETERS:
            state_figure = state_by_delay_figure(run_states, parameter)
            state_figure.savefig(output_dir / f"{parameter}_state_by_delay.png", dpi=200)
            plt.close(state_figure)
            delta_figure = effect_by_delay_figure(run_effects, parameter)
            delta_figure.savefig(output_dir / f"{parameter}_on_minus_off.png", dpi=200)
            plt.close(delta_figure)
        enriched.write_parquet(output_dir / "enriched_selected_fits.parquet", compression="zstd")
        run_states.write_csv(output_dir / "run_state_summary.csv")
        run_effects.write_csv(output_dir / "within_run_effects.csv")
        condition_effects.write_csv(output_dir / "condition_effects.csv")
        coverage.write_csv(output_dir / "condition_coverage.csv")
        brightness_audit.write_csv(output_dir / "brightness_audit.csv")
        brightness_coverage.write_csv(output_dir / "brightness_coverage.csv")
        join_audit.write_csv(output_dir / "join_audit.csv")
        chunk_audit.write_csv(output_dir / "chunk_audit.csv")
        print(f"Wrote pump–probe fitting analysis to {output_dir}")
    return


if __name__ == "__main__":
    app.run()
