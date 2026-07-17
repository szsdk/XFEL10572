import marimo

__generated_with = "0.23.8"
app = marimo.App(width="medium")

with app.setup:
    import os
    from pathlib import Path

    import emcfile as ef
    import marimo as mo
    import matplotlib.pylab as plt
    import numpy as np
    import polars as pl

    from spb_pipeline.config import load_config


@app.cell
def _():
    class EMCViewer:
        _detector_cache: dict[str, ef.Detector] = {}
        _renderer_cache: dict[str, ef.DetRender] = {}

        @classmethod
        def get_detector(cls, detector_path: str) -> ef.Detector:
            if detector_path not in cls._detector_cache:
                cls._detector_cache[detector_path] = ef.detector(detector_path)
            return cls._detector_cache[detector_path]

        @classmethod
        def get_renderer(cls, detector_path: str) -> ef.DetRender:
            if detector_path not in cls._renderer_cache:
                cls._renderer_cache[detector_path] = ef.det_render(
                    cls.get_detector(detector_path)
                )
            return cls._renderer_cache[detector_path]

    class FrameSelector:
        def __init__(self):
            self.get_position, self.set_position = mo.state(
                0,
                allow_self_loops=True,
            )

        def controls(self, frames: pl.DataFrame, position: int):
            max_position = frames.height - 1
            frame_ids = frames["frame_id"].to_numpy()

            def jump_to_pattern_id(value):
                self.set_position(int(value))

            def jump_to_frame_id(value):
                self.set_position(int(np.flatnonzero(frame_ids == int(value))[0]))

            pattern_slider = mo.ui.slider(
                start=0,
                stop=max_position,
                step=1,
                value=position,
                on_change=self.set_position,
                label=f"Selected frame position ({frames.height} matches):",
                full_width=True,
                debounce=True,
            )
            previous_frame_button = mo.ui.button(
                label="◀",
                value=position,
                disabled=position == 0,
                on_click=lambda value: max(0, int(value) - 1),
                on_change=self.set_position,
            )
            next_frame_button = mo.ui.button(
                label="▶",
                value=position,
                disabled=position == max_position,
                on_click=lambda value: min(max_position, int(value) + 1),
                on_change=self.set_position,
            )
            random_frame_button = mo.ui.button(
                label="Random",
                value=position,
                on_click=lambda value: int(np.random.randint(0, max_position + 1)),
                on_change=self.set_position,
            )
            pattern_id_input = mo.ui.number(
                start=0,
                stop=max_position,
                step=1,
                value=position,
                label="Pattern ID:",
                debounce=True,
                on_change=jump_to_pattern_id,
            )
            frame_id_input = mo.ui.number(
                step=1,
                value=int(frame_ids[position]),
                label="Frame ID:",
                debounce=True,
                on_change=jump_to_frame_id,
            )
            return mo.vstack(
                [
                    mo.md("### Pattern Selection"),
                    mo.hstack(
                        [
                            pattern_slider,
                            previous_frame_button,
                            next_frame_button,
                            random_frame_button,
                        ]
                    ),
                    mo.hstack([pattern_id_input, frame_id_input]),
                ]
            )

    def list_emc_files(emc_dir: str) -> list[str]:
        return [f.name for f in sorted(Path(emc_dir).glob("*.emc"))]

    def load_patterns(emc_file: str) -> ef.PatternsSOneFile:
        return ef.file_patterns(emc_file)

    def render_pattern(pattern: np.ndarray, detector_path: str) -> np.ndarray:
        return EMCViewer.get_renderer(detector_path).render(pattern)

    def get_pattern_stats(pattern: np.ndarray) -> dict:
        return {
            "mean": float(np.mean(pattern)),
            "std": float(np.std(pattern)),
            "min": float(np.min(pattern)),
            "max": float(np.max(pattern)),
            "sum": float(np.sum(pattern)),
            "median": float(np.median(pattern)),
        }

    def get_rendered_extent(detector_path: str) -> tuple[float, float, float, float]:
        return EMCViewer.get_renderer(detector_path).frame_extent(pixel_unit=True)

    return (
        FrameSelector,
        get_pattern_stats,
        get_rendered_extent,
        list_emc_files,
        load_patterns,
        render_pattern,
    )


@app.cell
def _():
    config = load_config(os.environ.get("SPB_PIPELINE_CONFIG", "configs/current.toml"))
    EMC_DIR = str(config.emc_dir)
    VDS_DIR = str(config.metadata_dir)
    DETECTOR_PATH = str(config.detector_file)
    return DETECTOR_PATH, EMC_DIR, VDS_DIR


@app.cell
def _():
    mo.md("""
    # EMC Diffraction Pattern Viewer

    Browse and visualize EMC diffraction patterns with detector geometry correction.
    """)
    return


@app.cell
def _(EMC_DIR, list_emc_files):
    emc_files = list_emc_files(EMC_DIR)
    default_file = "r0155.emc" if "r0155.emc" in emc_files else emc_files[0]
    file_selector = mo.ui.dropdown(
        options=emc_files,
        value=default_file,
        label="Select EMC file:",
        searchable=True,
        full_width=True,
    )
    mo.vstack(
        [
            mo.md(
                f"""
        ### File Selection
        Found {len(emc_files)} EMC files
        """
            ),
            file_selector,
        ]
    )
    return (file_selector,)


@app.cell
def _(EMC_DIR, file_selector, load_patterns):
    selected_file = file_selector.value
    patterns = load_patterns(f"{EMC_DIR}/{selected_file}")
    mo.md(f"Loaded {len(patterns)} patterns from {selected_file}")
    return patterns, selected_file


@app.cell
def _(VDS_DIR, selected_file):
    run = int(selected_file[1:5])
    selected_frames = (
        pl.scan_parquet(f"{VDS_DIR}/r{run:04d}_proc.parquet")
        .filter(pl.col("emc_id").is_not_null())
        .select(
            pl.col("emc_id").alias("idx"),
            "frame_id",
        )
        .sort("idx")
        .collect()
    )
    return (selected_frames,)


@app.cell(hide_code=True)
def _(FrameSelector):
    frame_selector = FrameSelector()
    get_frame_position = frame_selector.get_position
    return frame_selector, get_frame_position


@app.cell(hide_code=True)
def _(frame_selector, get_frame_position, selected_frames):
    selection_position = int(get_frame_position())
    pattern_selection = frame_selector.controls(selected_frames, selection_position)
    return (pattern_selection,)


@app.cell(hide_code=True)
def _():
    vmin_slider = mo.ui.slider(
        start=0,
        stop=100,
        step=1,
        value=0,
        debounce=True,
        label="Min intensity:",
        full_width=True,
    )
    vmax_slider = mo.ui.slider(
        start=0,
        stop=100,
        step=1,
        value=99,
        debounce=True,
        label="Max intensity:",
        full_width=True,
    )
    cmap_selector = mo.ui.dropdown(
        options=["viridis", "plasma", "inferno", "magma", "cividis", "gray"],
        value="magma",
        label="Color map:",
        full_width=True,
    )
    mo.vstack(
        [
            mo.md("### Visualization Controls"),
            vmin_slider,
            vmax_slider,
            cmap_selector,
        ]
    )
    return cmap_selector, vmax_slider, vmin_slider


@app.cell(hide_code=True)
def _(
    DETECTOR_PATH,
    get_frame_position,
    get_pattern_stats,
    patterns,
    render_pattern,
    selected_frames,
):
    frame_position = int(get_frame_position())
    idx = int(selected_frames[frame_position, "idx"])
    frame_id = int(selected_frames[frame_position, "frame_id"])
    pattern = patterns[idx]
    rendered = render_pattern(pattern, DETECTOR_PATH)
    stats = get_pattern_stats(pattern)

    mo.md(
        f"""
    ### Pattern {idx} Statistics

    - **Frame position**: {frame_position}
    - **Frame ID**: {frame_id}
    - **Mean**: {stats["mean"]:.4f}
    - **Std Dev**: {stats["std"]:.4f}
    - **Min**: {stats["min"]:.1f}
    - **Max**: {stats["max"]:.1f}
    - **Sum**: {stats["sum"]:.1f}
    - **Median**: {stats["median"]:.4f}
    """
    )
    return (rendered,)


@app.cell
def _(DETECTOR_PATH, cmap_selector, get_rendered_extent):
    fig_pattern, ax = plt.subplots(figsize=(10, 10))
    imshow_obj = ax.imshow(
        np.zeros((1, 1)),
        extent=get_rendered_extent(DETECTOR_PATH),
        origin="lower",
        cmap=cmap_selector.value,
    )
    fig_pattern.tight_layout()
    return fig_pattern, imshow_obj


@app.cell
def _(cmap_selector, fig_pattern, imshow_obj, rendered):
    cmap_selector
    imshow_obj.set_data(rendered)
    mi = mo.mpl.interactive(fig_pattern)
    return (mi,)


@app.cell
def _(imshow_obj, rendered, vmax_slider, vmin_slider):
    visible_pixels = np.asarray(rendered)[np.asarray(rendered) > 0]
    vmin = np.percentile(visible_pixels, vmin_slider.value)
    vmax = np.percentile(visible_pixels, vmax_slider.value)
    imshow_obj.set_clim(vmin=vmin, vmax=vmax)
    return


@app.cell
def _(mi, pattern_selection):
    mo.vstack([mi, pattern_selection])
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ---

    ### About

    This viewer displays diffraction patterns from EMC files with detector geometry correction.

    - **Data source and detector geometry**: selected by `SPB_PIPELINE_CONFIG`
      (defaults to `configs/current.toml`)
    """)
    return


if __name__ == "__main__":
    app.run()
