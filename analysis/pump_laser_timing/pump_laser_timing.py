import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import h5py
    import matplotlib.pyplot as plt
    import numpy as np
    from pathlib import Path
    from scipy.signal import find_peaks

    return Path, find_peaks, h5py, mo, np, plt


@app.cell
def _(mo):
    mo.md(r"""
    # Pump-laser timing from recorded waveforms

    This notebook checks the beamtime's `ON/OFF/OFF` assignment against the
    digitized timing signals. It compares the **X-ray reference** with the
    **800 nm photodiode** on the same digitizer and determines which X-ray
    pulse is coincident with each laser pulse.

    The result describes the *scheduled laser timing*. A photodiode upstream
    of a shutter cannot by itself prove that the laser reached the sample, so
    the run-level `Laser On/Off scheme` in `run_info.csv` must also be used.
    """)
    return


@app.cell
def _(mo):
    run = mo.ui.dropdown(
        options={
            "r0024 — No laser control": 24,
            "r0025 — ON/OFF/OFF": 25,
            "r0026 — ON/OFF/OFF": 26,
            "r0155 — ON/OFF/OFF": 155,
            "r0190 — ON/OFF/OFF": 190,
        },
        value="r0025 — ON/OFF/OFF",
        label="Run",
    )
    n_trains = mo.ui.slider(1, 100, value=20, step=1, label="Waveforms to median")
    mo.hstack([run, n_trains], justify="start", gap=2)
    return n_trains, run


@app.cell
def _(Path, h5py, n_trains, np, run):
    raw_dir = Path(
        f"/gpfs/exfel/exp/SPB/202601/p010572/raw/r{run.value:04d}"
    )
    digi_file = sorted(raw_dir.glob(f"RAW-R{run.value:04d}-DIGI02-S*.h5"))[0]
    source = "INSTRUMENT/SPB_LAS_SYS/ADC/UTC1-1"
    xray_path = f"{source}:channel_0.output/data/rawDataVolt"
    laser_path = f"{source}:channel_1.output/data/rawDataVolt"

    # Read only a small slice from one sequence file. Calling ndarray() on the
    # complete source would unnecessarily load every 65,536-sample waveform.
    with h5py.File(digi_file, "r") as h5:
        count = min(n_trains.value, h5[xray_path].shape[0])
        xray_traces = h5[xray_path][:count]
        laser_traces = h5[laser_path][:count]

    xray_waveform = np.median(xray_traces, axis=0)
    laser_waveform = np.median(laser_traces, axis=0)
    xray_waveform -= np.median(xray_waveform)
    laser_waveform -= np.median(laser_waveform)
    return digi_file, laser_waveform, xray_traces, xray_waveform


@app.cell
def _(np, plt, xray_traces):
    plt.plot(np.median(xray_traces[:, :6000], axis=0))
    return


@app.cell
def _(find_peaks, laser_waveform, np, xray_waveform):
    # The acquisition begins with a short trigger transient. The pulse train is
    # safely after sample 1500 for all inspected runs.
    acquisition_start = 1500
    xray_peaks, _ = find_peaks(xray_waveform, prominence=0.05, distance=50)
    laser_peaks, _ = find_peaks(laser_waveform, prominence=0.01, distance=200)
    xray_peaks = xray_peaks[xray_peaks >= acquisition_start]
    laser_peaks = laser_peaks[laser_peaks >= acquisition_start]

    # Match each laser peak to its nearest X-ray-reference peak.
    nearest_xray = np.abs(
        laser_peaks[:, np.newaxis] - xray_peaks[np.newaxis, :]
    ).argmin(axis=1)
    offsets = laser_peaks - xray_peaks[nearest_xray]
    matched = np.abs(offsets) <= 5
    matched_ordinals = nearest_xray[matched]
    matched_offsets = offsets[matched]
    return laser_peaks, matched_offsets, matched_ordinals, xray_peaks


@app.cell
def _(laser_peaks, matched_offsets, matched_ordinals, mo, np, xray_peaks):
    xray_spacing = float(np.median(np.diff(xray_peaks)))
    laser_spacing = float(np.median(np.diff(laser_peaks)))
    spacing_ratio = laser_spacing / xray_spacing
    phase_residues, phase_counts = np.unique(matched_ordinals % 3, return_counts=True)
    phase_summary = ", ".join(
        f"residue {int(r)}: {int(c)}" for r, c in zip(phase_residues, phase_counts)
    )
    median_offset = float(np.median(matched_offsets))
    mo.md(
        f"""
        ## Measured result

        - X-ray peak spacing: **{xray_spacing:.0f} digitizer samples**
        - 800 nm peak spacing: **{laser_spacing:.0f} digitizer samples**
        - Spacing ratio: **{spacing_ratio:.3f}**
        - Laser-to-nearest-X-ray offset: **{median_offset:+.1f} samples**
        - Matched X-ray ordinal modulo 3: **{phase_summary}**

        A ratio of 3 means one laser pulse for every three X-ray pulses. Residue
        zero means the laser coincides with X-ray ordinals `0, 3, 6, ...`.
        """
    )
    return


@app.cell
def _(laser_peaks, laser_waveform, np, plt, run, xray_peaks, xray_waveform):
    first = int(xray_peaks[0] - 100)
    last = int(xray_peaks[min(11, len(xray_peaks) - 1)] + 100)
    samples = np.arange(first, last)

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), constrained_layout=True)
    axes[0].plot(samples, xray_waveform[first:last], label="X-ray reference", lw=1.4)
    axes[0].plot(samples, laser_waveform[first:last], label="800 nm photodiode", lw=1.4)
    xp = xray_peaks[(xray_peaks >= first) & (xray_peaks < last)]
    lp = laser_peaks[(laser_peaks >= first) & (laser_peaks < last)]
    axes[0].scatter(xp, xray_waveform[xp], s=22, zorder=3)
    axes[0].scatter(lp, laser_waveform[lp], s=30, zorder=3)
    for ordinal, position in enumerate(xp):
        axes[0].annotate(
            f"X{ordinal}\npid {4 * ordinal}",
            (position, xray_waveform[position]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=7,
        )
    axes[0].set(title=f"Run {run.value}: first 12 X-ray pulses", ylabel="Voltage (V)")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    axes[1].plot(xray_peaks, np.diff(xray_peaks, prepend=np.nan), ".", label="X-ray spacing")
    axes[1].plot(laser_peaks, np.diff(laser_peaks, prepend=np.nan), ".", label="800 nm spacing")
    axes[1].axhline(96, color="C0", alpha=0.5)
    axes[1].axhline(288, color="C1", alpha=0.5)
    axes[1].set(xlabel="Digitizer sample", ylabel="Spacing (samples)", title="Peak-to-peak spacing")
    axes[1].legend()
    axes[1].grid(alpha=0.2)
    fig
    return


@app.cell
def _(mo, run):
    scheme = "No laser" if run.value == 24 else "ON/OFF/OFF"
    rows = []
    for pulse_id in range(0, 28, 4):
        scheduled = scheme == "ON/OFF/OFF" and pulse_id % 12 == 0
        rows.append({"pulseId": pulse_id, "scheduled_pump_on": scheduled})
    mo.vstack(
        [
            mo.md(
                f"""
                ## Event-level assignment

                Run {run.value} is treated as `{scheme}`. For `ON/OFF/OFF` runs,
                the waveform establishes the following scheduled-state formula:

                ```python
                pump_on = (pulse_id % 12) == 0
                ```

                `trainId` identifies the train, but does not change the phase—the
                pattern restarts at pulse zero in every train. The VDS begins at
                `pulseId=4`, so its visible sequence starts `OFF, OFF, ON`.
                """
            ),
            mo.ui.table(rows, selection=None),
        ]
    )
    return


@app.cell
def _(digi_file, mo):
    mo.md(f"""
    ### Provenance and interpretation

    Source file: `{digi_file}`

    The photodiode establishes timing and phase. It does **not** prove that
    the pump reached the sample: the nominal no-laser control also records
    the upstream timing train. Always combine the pulse formula with the
    run-level scheme (and, when needed, shutter/sample-path diagnostics).
    """)
    return


if __name__ == "__main__":
    app.run()
