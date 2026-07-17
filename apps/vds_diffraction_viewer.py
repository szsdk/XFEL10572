import marimo

__generated_with = "0.23.14"
app = marimo.App(
    width="medium",
    layout_file="layouts/vds_diffraction_viewer_v2.grid.json",
)

with app.setup:
    import marimo as mo
    import numpy as np
    import matplotlib.pylab as plt
    from pathlib import Path
    import emcfile as ef
    import h5py
    from typing import Optional
    import os
    from spb_pipeline.config import load_config


@app.cell
def _():
    """VDS/CXI viewer utilities."""


    class VDSViewer:
        """Helper class for viewing VDS CXI diffraction patterns."""

        _detector_cache: Optional[ef.Detector] = None
        _renderer_cache: Optional[ef.DetRender] = None

        @classmethod
        def get_detector(cls, detector_path: str) -> ef.Detector:
            """Load detector with caching."""
            if cls._detector_cache is None:
                cls._detector_cache = ef.detector(detector_path)
            return cls._detector_cache

        @classmethod
        def get_renderer(cls, detector_path: str) -> ef.DetRender:
            """Get detector renderer with caching."""
            if cls._renderer_cache is None:
                det = cls.get_detector(detector_path)
                cls._renderer_cache = ef.det_render(det)
            return cls._renderer_cache

        @classmethod
        def clear_cache(cls):
            """Clear cached objects."""
            cls._detector_cache = None
            cls._renderer_cache = None


    class CXIPatterns:
        """Lazy reader for VDS CXI files."""

        data_path = "entry_1/instrument_1/detector_1/data"
        litpixels_path = "entry_1/instrument_1/litpixels"
        train_id_path = "entry_1/trainId"
        pulse_id_path = "entry_1/pulseId"
        inner_module_indices = (3, 4, 11, 12)

        def __init__(self, cxi_file: str):
            self.path = cxi_file
            self.file = h5py.File(cxi_file, "r")
            self.data = self.file[self.data_path]
            self.litpixels = self.file[self.litpixels_path]
            self.train_ids = self.file[self.train_id_path]
            self.pulse_ids = self.file[self.pulse_id_path]

        def __len__(self) -> int:
            return self.data.shape[0]

        def __getitem__(self, idx: int) -> np.ndarray:
            return np.asarray(self.data[idx]).reshape(-1)

        def frame_id(self, idx: int) -> int:
            train_id = int(self.train_ids[idx])
            pulse_id = int(self.pulse_ids[idx])
            return (train_id << 12) + pulse_id

        def inner_litpixel_sum(self, idx: int) -> int:
            return int(np.sum(self.litpixels[idx, self.inner_module_indices]))

        def inner_litpixel_sums(self) -> np.ndarray:
            litpixels = np.asarray(
                self.litpixels[:, self.inner_module_indices],
                dtype=np.int64,
            )
            return litpixels.sum(axis=1)


    def list_cxi_files(cxi_dir: str) -> list[str]:
        """List all CXI files in a directory, sorted."""
        cxi_path = Path(cxi_dir)
        if not cxi_path.exists():
            return []
        cxi_files = sorted(cxi_path.glob("*.cxi"))
        return [f.name for f in cxi_files]


    def load_patterns(cxi_file: str) -> CXIPatterns:
        """Load patterns from a VDS CXI file."""
        return CXIPatterns(cxi_file)


    def render_pattern(
        pattern: np.ndarray,
        detector_path: str,
    ) -> np.ndarray:
        """Render a single pattern using detector geometry."""
        renderer = VDSViewer.get_renderer(detector_path)
        return renderer.render(pattern)


    def get_pattern_stats(pattern: np.ndarray) -> dict:
        """Get statistics about a pattern."""
        return {
            "mean": float(np.mean(pattern)),
            "std": float(np.std(pattern)),
            "min": float(np.min(pattern)),
            "max": float(np.max(pattern)),
            "sum": float(np.sum(pattern)),
            "median": float(np.median(pattern)),
        }


    def get_rendered_extent(
        detector_path: str,
    ) -> tuple[float, float, float, float]:
        """Get the extent (xmin, xmax, ymin, ymax) of rendered image."""
        renderer = VDSViewer.get_renderer(detector_path)
        return renderer.frame_extent(pixel_unit=True)

    return (
        get_pattern_stats,
        get_rendered_extent,
        list_cxi_files,
        load_patterns,
        render_pattern,
    )


@app.cell
def _():
    # Configuration
    pipeline_config = load_config(
        os.environ.get("SPB_PIPELINE_CONFIG", "configs/current.toml")
    )
    CXI_DIR = str(pipeline_config.vds_dir / "proc")
    DETECTOR_PATH = str(pipeline_config.detector_file)
    return CXI_DIR, DETECTOR_PATH


@app.cell
def _():
    mo.md("""
    # VDS Diffraction Pattern Viewer

    Browse and visualize VDS CXI diffraction patterns from the European XFEL (ExFEL) with detector geometry correction.
    """)
    return


@app.cell
def _(CXI_DIR, list_cxi_files):
    # File selection
    cxi_files = list_cxi_files(CXI_DIR)
    file_selector = mo.ui.dropdown(
        options=cxi_files,
        value=cxi_files[0] if cxi_files else None,
        label="Select CXI file:",
        searchable=True,
        full_width=True,
    )
    mo.vstack(
        [
            mo.md(
                f"""
        ### File Selection
        Found {len(cxi_files)} CXI files
        """
            ),
            file_selector,
        ]
    )
    return (file_selector,)


@app.cell
def _(CXI_DIR, file_selector, load_patterns):
    selected_file = file_selector.value
    if selected_file:
        file_path = f"{CXI_DIR}/{selected_file}"
        patterns = load_patterns(file_path)
        num_patterns = len(patterns)
    else:
        patterns = None
        num_patterns = 0

    status = None
    if num_patterns > 0:
        status = mo.md(
            f"Loaded {num_patterns} patterns from {selected_file}",
        )
    status
    return num_patterns, patterns, selected_file


@app.cell
def _(num_patterns, patterns):
    if num_patterns > 0:
        inner_litpixel_sums = patterns.inner_litpixel_sums()
    else:
        inner_litpixel_sums = np.array([], dtype=np.int64)
    return (inner_litpixel_sums,)


@app.cell
def _(inner_litpixel_sums, litpixel_min_slider):
    if len(inner_litpixel_sums) > 0:
        fig_litpixels, ax_litpixels = plt.subplots(figsize=(7, 4))
        ax_litpixels.hist(inner_litpixel_sums, bins=np.linspace(10, 10000, 200))
        ax_litpixels.set_yscale('log')
        if litpixel_min_slider is not None:
            ax_litpixels.axvline(
                litpixel_min_slider.value,
                color="tab:red",
                linewidth=2,
            )
        ax_litpixels.set_xlabel("Inner module litpixels sum (modules 3, 4, 11, 12)")
        ax_litpixels.set_ylabel("Frames")
        fig_litpixels.tight_layout()
        litpixels_hist = mo.mpl.interactive(fig_litpixels)
    else:
        litpixels_hist = None
    litpixels_hist
    return


@app.cell
def _(inner_litpixel_sums, num_patterns):
    if num_patterns > 0 and len(inner_litpixel_sums) > 0:
        min_litpixels = int(inner_litpixel_sums.min())
        max_litpixels = int(inner_litpixel_sums.max())
        default_min_litpixels = int(np.percentile(inner_litpixel_sums, 95))
        litpixel_min_slider = mo.ui.slider(
            start=min_litpixels,
            stop=max_litpixels,
            step=1,
            value=default_min_litpixels,
            label="Minimum inner-module litpixels sum:",
            full_width=True,
            debounce=True,
        )
    else:
        litpixel_min_slider = None
    return (litpixel_min_slider,)


@app.cell
def _(inner_litpixel_sums, litpixel_min_slider):
    if litpixel_min_slider is not None:
        selected_indices = np.flatnonzero(
            inner_litpixel_sums >= litpixel_min_slider.value
        )
    else:
        selected_indices = np.array([], dtype=np.int64)
    return (selected_indices,)


@app.cell
def _(selected_file):
    run = int(selected_file[1:5]) if selected_file else None
    return


@app.cell(hide_code=True)
def _(
    DETECTOR_PATH,
    get_pattern_stats,
    inner_litpixel_sums,
    pattern_slider,
    patterns,
    render_pattern,
    selected_indices,
):
    idx = int(selected_indices[pattern_slider.value])
    pattern = patterns[idx]
    frame_id = patterns.frame_id(idx)
    inner_litpixel_sum = int(inner_litpixel_sums[idx])

    # Render the pattern
    rendered = render_pattern(pattern, DETECTOR_PATH)
    stats = get_pattern_stats(pattern)

    mo.md(
        f"""
    ### Pattern {idx} Statistics

    - **Frame ID**: {frame_id}
    - **Inner-module litpixels sum (3, 4, 11, 12)**: {inner_litpixel_sum}
    - **Mean**: {stats["mean"]:.4f}
    - **Std Dev**: {stats["std"]:.4f}
    - **Min**: {stats["min"]:.1f}
    - **Max**: {stats["max"]:.1f}
    - **Sum**: {stats["sum"]:.1f}
    - **Median**: {stats["median"]:.4f}
    """
    )
    return (rendered,)


@app.cell(hide_code=True)
def _():
    vmin_slider = mo.ui.slider(
        start=0,
        stop=100,
        step=1,
        value=0,
        debounce=True,
        label="Min intensity (percentile):",
        full_width=True,
    )
    vmax_slider = mo.ui.slider(
        start=0,
        stop=100,
        step=1,
        value=15,
        debounce=True,
        label="Max intensity (percentile):",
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


@app.cell
def _():
    lims = {"x": (None, None), "y": (None, None)}
    return (lims,)


@app.cell
def _():
    keep_lims = mo.ui.run_button(label="Keep lim")
    reset_lims = mo.ui.run_button(label="Reset lim")
    return (keep_lims,)


@app.cell
def _(ax, keep_lims, lims):
    keep_lims.value
    lims["x"] = ax.get_xlim()
    lims["y"] = ax.get_ylim()
    return


@app.cell
def _(
    DETECTOR_PATH,
    cmap_selector,
    get_rendered_extent,
    lims,
    rendered,
    vmax_slider,
    vmin_slider,
):
    fig_pattern, ax = plt.subplots(figsize=(10, 10))
    imshow_obj = ax.imshow(
        rendered,
        extent=get_rendered_extent(DETECTOR_PATH),
        origin="lower",
        vmin=vmin_slider.value,
        vmax=vmax_slider.value,
        cmap=cmap_selector.value,
    )
    ax.set_xlim(lims["x"])
    ax.set_ylim(lims["y"])
    fig_pattern.tight_layout()
    return ax, fig_pattern


@app.cell(hide_code=True)
def _(litpixel_min_slider, selected_indices):
    if litpixel_min_slider is not None and len(selected_indices) > 0:
        pattern_slider = mo.ui.slider(
            start=0,
            stop=len(selected_indices) - 1,
            step=1,
            label=f"Selected frame position ({len(selected_indices)} matches):",
            full_width=True,
            debounce=True,
        )
        pattern_selection = mo.vstack(
            [
                mo.md("### Pattern Selection"),
                litpixel_min_slider,
                pattern_slider,
            ]
        )
    elif litpixel_min_slider is not None:
        pattern_slider = None
        pattern_selection = mo.vstack(
            [
                mo.md("### Pattern Selection\nNo frames match the current threshold"),
                litpixel_min_slider,
            ]
        )
    else:
        pattern_slider = None
        pattern_selection = mo.md("### Pattern Selection\nSelect a file first")

    pattern_selection
    return (pattern_slider,)


@app.cell
def _(fig_pattern, keep_lims):
    mo.vstack([mo.mpl.interactive(fig_pattern), keep_lims])
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ---

    ### About

    This viewer displays diffraction patterns from VDS CXI HDF5 files,
    with automatic mapping to 2D detector coordinates using the detector geometry file.

    **Features:**
    - Interactive matplotlib visualization
    - Real-time intensity scaling with percentile controls
    - Multiple colormap options
    - Pattern statistics display
    - Inner-module litpixels histogram and threshold-based frame selection
    - Frame ID display as `(train_id << 12) + pulse_id`
    - **Zoom Persistence**: Zoom/pan region is automatically preserved when changing patterns

    **How to use:**
    1. Select a CXI file and pattern
    2. Zoom/pan to your region of interest in the visualization
    3. Change the pattern index - your zoom region will be preserved!

    - **Data source**: selected by `SPB_PIPELINE_CONFIG` (defaults to `configs/current.toml`)
    - **Detector geometry**: selected by the active experiment configuration
    - **Visualization**: Matplotlib with detector geometry rendering
    """)
    return


if __name__ == "__main__":
    app.run()
