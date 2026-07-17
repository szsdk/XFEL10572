"""Render a gallery of 2D NeoEMC class models."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_gallery(result: Path, output: Path | None = None) -> Path:
    output = output or result.with_suffix(".png")
    with h5py.File(result, "r") as handle:
        models = handle["models"][...]
        iteration = int(handle.attrs["iteration"])
        counts = handle["class_counts"][...] if "class_counts" in handle else None
    columns = min(4, len(models))
    rows = math.ceil(len(models) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4 * rows), squeeze=False)
    for index, (axis, model) in enumerate(zip(axes.flat, models, strict=False)):
        positive = model[model > 0]
        vmax = np.percentile(positive, 99.5) if positive.size else 1
        axis.imshow(np.log1p(model), origin="lower", cmap="magma", vmin=0, vmax=np.log1p(vmax))
        suffix = "" if counts is None else f" — {int(counts[index]):,} patterns"
        axis.set_title(f"Class {index:02d}{suffix}")
        axis.set_axis_off()
    for axis in axes.flat[len(models):]:
        axis.set_visible(False)
    fig.suptitle(f"NeoEMC 2D reconstruction — iteration {iteration}")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(render_gallery(args.result, args.output))


if __name__ == "__main__":
    main()
