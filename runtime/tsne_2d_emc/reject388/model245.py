"""Measure the two published apertures and detector-frame counts in matched bp20 populations."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.patches import Circle
from prepare import BASE, ROOT

from xfel10572.emc_viewer import model_pixels


def main():
    before, after = BASE / "bp20", ROOT / "bp20"
    coverage = pl.read_parquet(ROOT / "coverage.parquet").filter(
        (pl.col.cohort == "bp20") & ~pl.col.rejected
    )
    retained = coverage.select(
        pl.col.frame_id.alias("hit_id"),
        "asic72_v2",
        "clean_photons_40_400",
        "isolated_clean",
        "isolated_strips",
    )
    populations = []
    for g in (0, 4):
        path = f"iter{g:04d}/max_loglikeli.parquet"

        def winners(folder, label):
            return pl.read_parquet(
                folder / path, columns=["hit_id", "model_id"]
            ).rename({"model_id": label})

        matches = retained.join(
            winners(before, "before"), on="hit_id", validate="1:1"
        ).join(winners(after, "after"), on="hit_id", validate="1:1")
        assert len(matches) == len(retained)
        assignment_counts = (
            matches.group_by("after").len().rename({"len": "new_population"})
        )
        peers = (
            matches.filter(pl.col.before == 245)
            .group_by("after")
            .agg(
                pl.len().alias("shared"),
                pl.col.asic72_v2.sum(),
                pl.col.clean_photons_40_400.sum(),
                pl.col.isolated_clean.sum(),
                pl.col.isolated_strips.sum(),
            )
            .join(assignment_counts, on="after")
            .sort(["shared", "after"], descending=[True, False])
        )
        populations.append(peers.with_columns(pl.lit(g).alias("generation")))
    pl.concat(populations).write_csv(ROOT / "model245-populations.csv")
    primary = populations[-1].row(0, named=True)["after"]
    # Model IDs retain their birth-generation intervals even if some fits are rejected.
    birth = 0 if primary < 256 else 1 + (primary - 256) // 512
    old = model_pixels(before, 0, 245)
    y, x = np.indices(old.shape) - len(old) // 2
    r = np.hypot(y, x)
    disks = [np.hypot(y - sign * 24, x - sign * 45) <= 6 for sign in (-1, 1)]
    other = (abs(r - 51) <= 6) & ~(disks[0] | disks[1])
    attempted = pl.read_parquet(after / "iter0000/quality/0030.parquet")
    records, images = [], {}
    for label, mid, image in [
        ("CNI-148 source", 245, old),
        ("Largest retained G4 overlap", primary, model_pixels(after, birth, primary)),
    ] + [
        ("Refit shard 30", mid, model_pixels(after, 0, mid))
        for mid in attempted.filter(pl.col.accepted)["model_id"]
    ]:
        background = image[other].mean()
        left, right = [image[d].mean() / background for d in disks]
        records.append(
            dict(
                population=label,
                model_id=mid,
                minus_contrast=left,
                plus_contrast=right,
                combined_contrast=(left + right) / 2,
                reference_intensity=background,
            )
        )
        images[label, mid] = image
    pl.DataFrame(records).write_csv(ROOT / "model245-contrast.csv")
    panels = [
        ("CNI-148 source", 245),
        ("Refit shard 30", 245),
        ("Largest retained G4 overlap", primary),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for ax, key in zip(axes, panels):
        ax.set(title=f"{key[0]}\nmodel {key[1]}", xticks=[], yticks=[])
        if key not in images:
            ax.text(0.5, 0.5, "Model rejected", ha="center", transform=ax.transAxes)
            continue
        view = ax.imshow(
            np.where((r >= 10) & (r <= 79), images[key], np.nan),
            origin="lower",
            vmin=0,
            vmax=0.5,
            cmap="inferno",
        )
        for sign in (-1, 1):
            ax.add_patch(
                Circle(
                    (len(old) // 2 + 45 * sign, len(old) // 2 + 24 * sign),
                    6,
                    fill=False,
                    color="cyan",
                    lw=0.8,
                )
            )
    fig.colorbar(view, ax=axes, label="Model intensity")
    fig.savefig(ROOT / "model245.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
