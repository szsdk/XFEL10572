"""Paired measured frames and fixed-G4-class, fixed-angle count/exposure averages."""

import json

import matplotlib

matplotlib.use("Agg")
import emcfile as ef
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from common import EXPANDED, OUT, SAMPLES, geometry, sha, source

from xfel10572.aligned_mean import aligned_means
from xfel10572.emc_viewer import model_pixels


def review():
    rows = pl.read_parquet(OUT / "coverage.parquet").filter(~pl.col.rejected)
    manifest = json.loads((OUT / "detectors/detectors.json").read_text())
    det, radius, _ = geometry()
    ann = (det.mask == 0) & (radius >= 40) & (radius <= 400)
    projected = ef.project_detector_to_2d(det[ann], pixel_space="real")
    cmap = plt.get_cmap("magma").with_extremes(bad="#a4bdc1")
    fig, axes = plt.subplots(7, 4, figsize=(11, 15), layout="constrained")
    fig2, bx = plt.subplots(4, 3, figsize=(9, 11), layout="constrained")
    ids, angles, refs = [], [], {}
    for j, g in enumerate(rows.partition_by("cohort")):
        name = g["cohort"][0]
        fraction = pl.col.removed_all / pl.col.photons_all_good
        peak = (
            g.filter(pl.col.low_signal)
            .sort(fraction, descending=True)
            .row(0, named=True)
        )
        bright = (
            g.filter(pl.col.photons_40_400 >= g["photons_40_400"].quantile(0.99))
            .sort([fraction, "photons_40_400"], descending=[False, True])
            .row(0, named=True)
        )
        for k, r in enumerate([peak, bright]):
            bad = np.zeros(65536, bool)
            bad[manifest[r["scope"]]["bin4_added"]] = True
            raw = ef.file_patterns(source(r["run"]))[r["emc_id"]]
            use = det.mask == 0
            if k == 0:
                center = (
                    np.argmax(raw * bad) if (raw * bad).max() else np.argmax(raw * use)
                )
                use &= np.max(abs(det.coor[:, :2] - det.coor[center, :2]), axis=1) < 22
            else:
                use &= ann
            xy = det.coor[use, :2]
            vmax = max(1, raw[use].max() if k == 0 else np.quantile(raw[use], 0.997))
            for after in range(2):
                ax = axes[j, 2 * k + after]
                values = raw[use].astype(float)
                if after:
                    values[bad[use]] = np.nan
                if k == 0:
                    ax.scatter(
                        *xy.T,
                        c=np.ma.masked_invalid(values),
                        plotnonfinite=True,
                        marker="s",
                        s=27,
                        cmap=cmap,
                        vmin=0,
                        vmax=vmax,
                    )
                else:
                    ax.imshow(
                        ef.detector_renderer(det[use]).render(values),
                        origin="lower",
                        cmap=cmap,
                        vmin=0,
                        vmax=vmax,
                    )
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0:
                    ax.set_title(
                        ["Defect patch", "After mask", "Bright control", "After mask"][
                            2 * k + after
                        ]
                    )
                if k == 0 and not after:
                    ax.set_ylabel(name)
                ax.set_xlabel(
                    f"r{r['run']:04d} · pulse {r['pulse_id']} · {int(np.nansum(values)):,} photons",
                    fontsize=8,
                )
            ids.append(
                (
                    name,
                    ["low-signal patch", "bright control"][k],
                    r["frame_id"],
                    r["scope"],
                    int(raw[use].sum()),
                    int(raw[use & ~bad].sum()),
                )
            )
        if name not in SAMPLES:
            continue
        ax = bx[list(SAMPLES).index(name)]
        root = EXPANDED / name
        assigned = root / "iter0004/max_loglikeli.parquet"
        refs[str(assigned.resolve())] = sha(assigned)
        assigned_rows = g.filter(pl.col.pulse_id == 528).join(
            pl.read_parquet(assigned, columns=["hit_id", "model_id"]),
            left_on="frame_id",
            right_on="hit_id",
            validate="1:1",
        )
        model_id = (
            1323
            if name == "bp30"
            else assigned_rows.group_by("model_id")
            .len()
            .sort(["len", "model_id"], descending=[True, False])["model_id"][0]
        )
        hits = assigned_rows.filter(pl.col.model_id == model_id).sort("frame_id")
        assert hits.height and hits["scope"].n_unique() == 1
        gen = 0 if model_id < 256 else 1 + (model_id - 256) // 512
        registry = root / f"model_registry/iter{gen:04d}.parquet"
        refs[str(registry.resolve())] = sha(registry)
        model = np.nan_to_num(model_pixels(root, gen, model_id))
        raw = np.stack(
            [
                ef.file_patterns(source(r))[i][ann]
                for r, i in hits.select("run", "emc_id").iter_rows()
            ]
        )
        include = ~np.isin(
            np.flatnonzero(ann), manifest[hits["scope"][0]]["bin4_added"]
        )
        best, (before, after) = aligned_means(raw, projected, model, include)
        angles.append(
            hits.select("cohort", "frame_id", "scope", "model_id").with_columns(
                pl.Series("degrees", best)
            )
        )
        lim = np.nanquantile(before, 0.995)
        dif = after - before
        dl = max(np.nanquantile(np.abs(dif), 0.999), 1e-4)
        for col, (im, title) in enumerate(
            [(before, "Original"), (after, "Clean"), (dif, "Clean − original")]
        ):
            v = ax[col].imshow(
                im,
                origin="lower",
                cmap="coolwarm" if col == 2 else cmap,
                vmin=-dl if col == 2 else 0,
                vmax=dl if col == 2 else lim,
            )
            ax[col].set(xticks=[], yticks=[], title=title)
            fig2.colorbar(v, ax=ax[col], shrink=0.63)
        ax[0].set_ylabel(f"{name} · model {model_id}\n{len(hits)} matched hits")
    fig.suptitle(
        "Measured bin4 frames • same frame and scale within each pair\nBlue-grey marks excluded or unmeasured support"
    )
    fig.savefig(OUT / "frames.png", dpi=135)
    fig2.suptitle(
        "Pulse 528 · G4 assignments and original angles held fixed\nPhotons per corrected exposure"
    )
    fig2.savefig(OUT / "averages.png", dpi=135)
    plt.close("all")
    pl.DataFrame(
        ids,
        schema=[
            "cohort",
            "example",
            "frame_id",
            "scope",
            "original_photons",
            "clean_photons",
        ],
        orient="row",
    ).write_csv(OUT / "figure_frames.csv")
    pl.concat(angles).write_csv(OUT / "fixed_angles.csv")
    (OUT / "diagnostic_inputs.json").write_text(json.dumps(refs, indent=2))


if __name__ == "__main__":
    review()
