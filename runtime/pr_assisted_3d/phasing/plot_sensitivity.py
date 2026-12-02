"""Plot the measured-amplitude and unobserved-intensity errors of the phantom runs."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="asymmetric phantom run directory")
    parser.add_argument("output", type=Path, help="fresh PNG path under shared assets")
    args = parser.parse_args()
    report = args.run / "report.json"
    lines = (args.run / "artifacts.sha256").read_text().splitlines()
    expected = [line.split()[0] for line in lines if line.split()[1] == "report.json"]
    if expected != [hashlib.sha256(report.read_bytes()).hexdigest()]:
        raise ValueError("unverified phasing report")
    if not args.output.resolve().is_relative_to(Path("assets").resolve()):
        raise ValueError("write the figure under shared assets")
    rows = json.loads(report.read_text())["rows"]
    order = ["base", "short", "fixed_support", "inversion", "uniform"]
    labels = ["Shrinkwrap, 230 steps", "Shrinkwrap, 88 steps", "Fixed support",
              "Particle inversion", "Uniform core"]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.5, 3.9), layout="constrained")
    for ax, metric, title in zip(axes, ["measured_amplitude_rel_error", "missing_relative_error"],
                                  ["Measured amplitude error", "Missing intensity error"]):
        for noisy, color, marker, offset in [(False, "#09648b", "o", -0.10),
                                             (True, "#b85219", "x", 0.10)]:
            selected = [r for r in rows if r["noisy"] == noisy]
            ax.scatter([r[metric] for r in selected],
                       [order.index(r["constraint"]) + offset for r in selected],
                       marker=marker, s=35, color=color, label="Poisson" if noisy else "Clean")
        ax.set(xscale="log", xlabel="Relative L2 error", title=title)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(np.arange(len(order)), labels)
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper right", frameon=False)
    fig.suptitle("Asymmetric phantom with missing central data · two seeds per condition")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
