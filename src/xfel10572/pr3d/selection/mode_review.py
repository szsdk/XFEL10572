"""Screen saved bp30 fits and rerun consequential alternatives within discovery."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.spatial.transform import Rotation

from xfel10572.pr3d.inputs import FRAME_KEYS, InputRelease, sha256
from .provenance import HERE, RECEIPT, binding, publish, verify

STUDY = HERE.parents[3] / "runtime/pr_assisted_3d/selection"
STATE_COLUMNS = (
    "length_nm", "diameter_nm", "log10_background",
    "qx", "qy", "qz", "qw", "tip_index", "log_likelihood",
)
GAP = 2.0
REPLAY_TOLERANCE = (0.05, 0.02, 0.002, 0.05)
SOURCES = [HERE / "mode_review.py"]


def read_config(name):
    return json.loads((STUDY / name).read_text())


def verified_chunks(path, name, count, release, stream):
    paths = [path / f"{name}-{i:03d}" for i in range(count)]
    for i, stage in enumerate(paths):
        info = verify(stage)["binding"]
        if (info["chunk"], info["stream"], info["input_manifest"]) != (
            i, stream, sha256(release.path / "manifest.json")
        ):
            raise ValueError(f"Incorrect discovery lineage for {stage}")
    return paths


def fit_states(paths, tip_ratios):
    states = {}
    for path in paths:
        fit = pl.read_parquet(path / "fit.parquet")
        tips = np.argmin(
            np.abs(fit["tip_ratio"].to_numpy()[:, None] - np.array(tip_ratios)), axis=1
        )
        best = np.column_stack((
            fit.select("length_nm", "diameter_nm", "log10_background").to_numpy(),
            fit["fit_quaternion_xyzw"].to_numpy(), tips,
            fit["best_log_likelihood_no_exposure"].to_numpy(),
        ))
        with np.load(path / "posterior.npz", allow_pickle=False) as data:
            if not np.array_equal(data["frame_id"], fit["frame_id"]):
                raise ValueError(f"Misaligned fit and posterior at {path}")
            for key, peak, draws in zip(fit["frame_id"], best, data["draws"], strict=True):
                if key in states:
                    raise ValueError(f"Repeated fit for frame {key}")
                states[key] = (peak, draws.reshape(-1, 9))
    return states


def third_states(archived, replays):
    modes, comparisons = {}, []
    columns = ["alternative_length_nm", "alternative_diameter_nm",
               "alternative_abs_axis_z", "log_likelihood_change"]
    for original, replay in zip(archived, replays, strict=True):
        if verify(replay)["binding"]["upstream"].get(original.name) != sha256(original / RECEIPT):
            raise ValueError(f"Incorrect third-fit receipt for {replay}")
        a = pl.read_parquet(original / "paired.parquet")
        b = pl.read_parquet(replay / "paired.parquet")
        delta = np.abs(a.select(columns).to_numpy() - b.select(columns).to_numpy())
        match = (delta <= REPLAY_TOLERANCE).all(axis=1)
        comparisons.append(a.select("frame_id", *columns).with_columns(
            replay_matches=pl.Series(match),
            **{f"replay_absolute_delta_{name}": delta[:, i] for i, name in enumerate(columns)},
        ))
        with np.load(replay / "states.npz", allow_pickle=False) as data:
            if not np.array_equal(data["frame_id"], a["frame_id"]):
                raise ValueError(f"Misaligned third-fit states at {replay}")
            for key, peak, draws in zip(data["frame_id"], data["best"], data["draws"], strict=True):
                key = int(key)
                if key in modes:
                    raise ValueError(f"Repeated third fit for frame {key}")
                modes[key] = (peak, draws.reshape(-1, 9))
    return modes, pl.concat(comparisons)


def geometry(states, size):
    axis = Rotation.from_quat(states[:, 3:7]).as_matrix()[:, :, 2]
    polar = np.clip(np.floor(5 * np.abs(axis[:, 2])).astype(int), 0, 4)
    azimuth = (np.rad2deg(np.arctan2(axis[:, 1], axis[:, 0])) % 180 / 30).astype(int)
    eligible = ((states[:, :2] >= size[0]) & (states[:, :2] <= size[1])).all(axis=1)
    return axis, 6 * polar + azimuth, eligible


def mode_summary(states, size, rules):
    best = states[:, 8].argmax()
    close = states[:, 8] >= states[best, 8] - GAP
    axes, cells, eligible = geometry(states[close], size)
    peak = np.flatnonzero(close).tolist().index(best)
    angle = np.rad2deg(np.arccos(np.clip(np.abs(axes @ axes[peak]), 0, 1))).max()
    width = np.ptp(states[close, :2], axis=0)
    return dict(
        best_index=int(best), best_cell=int(cells[peak]), best_size=bool(eligible[peak]),
        best_score=float(states[best, 8]),
        size_any=bool(eligible.any()), size_all=bool(eligible.all()),
        cells=np.unique(cells).tolist(), eligible_cells=np.unique(cells[eligible]).tolist(),
        max_axis_deg=float(angle), length_span_nm=float(width[0]), diameter_span_nm=float(width[1]),
        geometry_agrees=bool(
            angle <= rules["max_refit_axis_change_deg"]
            and width[0] <= rules["max_refit_length_change_nm"]
            and width[1] <= rules["max_refit_diameter_change_nm"]
        ),
    )


def diverse_starts(states, peak_indices, size):
    axes, cells, eligible = geometry(states, size)
    order = np.argsort(-states[:, 8], kind="stable")
    head = order[0]
    sizes = np.flatnonzero(eligible[order] != eligible[head])
    angles = np.rad2deg(np.arccos(np.clip(np.abs(axes @ axes[head]), 0, 1)))
    cells_changed = np.flatnonzero((cells[order] != cells[head]) & ((cells[order] < 12) | (cells[head] < 12)))
    other = np.flatnonzero(
        (angles[order] > 12) | (np.abs(states[order, 0] - states[head, 0]) > 12)
        | (np.abs(states[order, 1] - states[head, 1]) > 3)
    )
    candidates = [head, *peak_indices]
    candidates += [order[indices[0]] for indices in (sizes, cells_changed, other) if len(indices)]
    choices = list(dict.fromkeys(candidates))
    choices.extend([head] * (6 - len(choices)))
    return states[choices[:6]]


def prepare(root, stream, release):
    v1 = root.with_name("bp30-v1")
    cfg, wide_cfg = read_config("config.json"), read_config("wide.json")
    rules = cfg["selection"]
    nominal = verified_chunks(v1 / stream, "fit", cfg["fit_chunks"], release, stream)
    wide = verified_chunks(v1 / "wide" / stream, "fit", wide_cfg["fit_chunks"], release, stream)
    third = verified_chunks(v1 / stream, "bounds", 8, release, stream)
    replay = verified_chunks(root / "third" / stream, "bounds", 8, release, stream)
    v1_select = v1 / stream / "select"
    if verify(v1_select)["binding"]["stream"] != stream:
        raise ValueError("Wrong saved selection stream")
    review_path = root / "review/cni154-seed-mode-review.csv"
    review = pl.read_csv(review_path, schema_overrides={"frame_id": pl.UInt64}).filter(
        pl.col.stream == stream
    )
    center = json.loads((v1_select / "summary.json").read_text())["diameter_center_nm"]
    size = np.column_stack((rules["length_nm"],
                            [center - rules["diameter_half_width_nm"],
                             center + rules["diameter_half_width_nm"]]))
    config = dict(
        rules=rules, size_nm=size.tolist(), likelihood_gap=GAP, side_on_polar_bins=[0, 1],
        nominal_receipts=[sha256(p / RECEIPT) for p in nominal],
        wide_receipts=[sha256(p / RECEIPT) for p in wide],
        third_receipts=[sha256(p / RECEIPT) for p in third],
        replay_receipts=[sha256(p / RECEIPT) for p in replay],
        review_attachment="01a23630-f509-7d1b-b516-0fa06844b6f4",
        review_sha256=sha256(review_path), replay_tolerance=REPLAY_TOLERANCE,
    )
    spec = binding("mode-review-prepare", release, config, stream, 0, SOURCES, [v1_select])
    with publish(root / stream / "plan", spec) as work:
        if work is None:
            return
        decisions = pl.read_parquet(v1_select / "decisions.parquet")
        fitted = decisions.filter("scheduled_fit").sort("run", "emc_id")
        if not review.select("frame_id", "polar_bin", "azimuth_bin").cast(
            fitted.select("frame_id", "polar_bin", "azimuth_bin").schema
        ).sort("frame_id").equals(
            decisions.filter("selected").select("frame_id", "polar_bin", "azimuth_bin").sort("frame_id")
        ):
            raise ValueError("Review attachment does not reconcile to the selected frames")
        n, w = (fit_states(group, cfg["tip_ratios"]) for group in (nominal, wide))
        t, third_audit = third_states(third, replay)
        archived = {r["frame_id"]: r for r in third_audit.iter_rows(named=True)}
        if set(n) != set(w) or set(n) != set(fitted["frame_id"]) or not set(t) <= set(n):
            raise ValueError("Saved fit frame universes differ")
        review_by_id = {r["frame_id"]: r for r in review.iter_rows(named=True)}
        rows, starts, envelope, offsets = [], [], [], [0]
        for frame in fitted.select(
            "frame_id", "selected", "seed_eligible", "good_local_mode", "good_refit_agreement"
        ).iter_rows(named=True):
            key = frame["frame_id"]
            pair = [n[key], w[key]]
            if key in t:
                pair.append(t[key])
            peaks = np.stack([peak for peak, _ in pair])
            states = np.concatenate((peaks, *(draws for _, draws in pair)))
            summary = mode_summary(states, size, rules)
            archive = archived.get(key)
            archived_score = None if archive is None else n[key][0][8] + archive["log_likelihood_change"]
            review_row = review_by_id.get(key, {})
            reviewer_gaps = [
                review_row.get(f"{bank}_min_discordant_draw_loglik_gap") for bank in ("nominal", "wide")
            ]
            reviewer_flags = any(gap is not None and gap <= GAP for gap in reviewer_gaps)
            side_on = any(cell < 12 for cell in summary["eligible_cells"])
            size_flip = summary["size_any"] and not summary["size_all"]
            archived_competitive = bool(
                archive is not None and not archive["replay_matches"]
                and archived_score >= summary["best_score"] - GAP
            )
            # Preserve the original pool. Consider previously rejected fits
            # when competitive draws affect the size decision or support side views.
            universe = (
                frame["seed_eligible"] or side_on or
                (frame["good_local_mode"] and frame["good_refit_agreement"] and size_flip)
            )
            target = universe and (
                side_on or size_flip or not summary["geometry_agrees"]
                or reviewer_flags or archived_competitive
                or (frame["selected"] and not summary["size_any"])
            )
            rows.append(dict(
                frame_id=key, considered=universe, targeted=target, saved_size_flip=size_flip,
                saved_side_on=side_on, reviewer_flag=reviewer_flags,
                archived_third_score=archived_score,
                archived_replay_matches=None if archive is None else archive["replay_matches"],
                saved_best_cell=summary["best_cell"], saved_best_log_likelihood=summary["best_score"],
            ))
            if target:
                starts.append(diverse_starts(states, range(len(peaks)), size))
            if universe:
                envelope.append(states[states[:, 8] >= summary["best_score"] - GAP])
            offsets.append(offsets[-1] + (len(envelope[-1]) if universe else 0))
        plan = pl.DataFrame(rows, schema_overrides={"frame_id": pl.UInt64})
        plan.write_parquet(work / "fit_screen.parquet")
        third_audit.write_parquet(work / "third_replay_audit.parquet")
        np.savez_compressed(
            work / "saved_modes.npz", frame_id=plan["frame_id"].to_numpy(),
            offsets=np.array(offsets), states=np.concatenate(envelope), columns=STATE_COLUMNS,
        )
        np.savez_compressed(
            work / "starts.npz", frame_id=plan.filter("targeted")["frame_id"].to_numpy(),
            states=np.stack(starts), columns=STATE_COLUMNS,
        )
        print(f"{stream}: {plan['considered'].sum()} considered, {len(starts)} targeted; "
              f"third replays matching {third_audit['replay_matches'].sum()}/{len(third_audit)}",
              flush=True)


def refit(root, stream, release, task, pilot):
    from .fitting import MODEL_KEYS, SOURCES as FIT_SOURCES
    from .mcmc import fit_counts
    from .model import Likelihood

    plan = root / stream / "plan"
    verify(plan)
    cfg = read_config("wide.json")
    model_config = {k: cfg[k] for k in MODEL_KEYS}
    model_config.update(chains=2, warmup=400, draws=1000, thin=5)
    run = read_config("mode_review.json")
    lanes, chunks = 4, run["chunks"]
    if not 0 <= task < lanes * chunks:
        raise ValueError("Slurm task is out of bounds")
    chunk, lane = divmod(task, lanes)
    seed = run["seed"] + (104729 if stream == "B" else 0) + task
    name = f"pilot-{task:03d}" if pilot else f"refit-{task:03d}"
    spec = binding("mode-review-refit", release, dict(
        model=model_config, seed=seed, chunks=chunks, lane=lane, pilot=pilot,
        partition="discovery", radius=(40, 240), start_source="saved" if lane < 3 else "sobol",
    ), stream, task, [*SOURCES, *FIT_SOURCES], [plan])
    with publish(root / stream / name, spec) as work:
        if work is None:
            return
        with np.load(plan / "starts.npz", allow_pickle=False) as data:
            indices = np.array_split(np.arange(len(data["frame_id"])), chunks)[chunk]
            if pilot:
                indices = indices[:3]
            frame_id = data["frame_id"][indices]
            starts = data["states"][indices, 2*lane:2*lane+2] if lane < 3 else None
        source = release.open("discovery", stream, radius=(40, 240))
        sparse, detector, actual = source.read(pl.DataFrame({"frame_id": frame_id}))
        counts = sparse.tocsr().toarray()
        frozen_quality = pl.read_parquet(
            root.with_name("bp30-v1") / stream / "select" / "decisions.parquet",
            columns=["frame_id", "photons_r40_240"],
        )
        expected = pl.DataFrame({"frame_id": frame_id}).join(
            frozen_quality, on="frame_id", how="left", validate="1:1", maintain_order="left",
        )["photons_r40_240"]
        if not np.array_equal(actual, frame_id) or not np.array_equal(expected, counts.sum(axis=1)):
            raise ValueError("Targeted refit changed frame order or frozen annular counts")
        likelihood = Likelihood(detector.coor, detector.factor, model_config, detector.ewald_rad)
        result = fit_counts(likelihood, counts, seed, None if starts is None else starts[..., :8])
        if starts is not None and not np.allclose(result["initial_score"], starts[..., 8], atol=0.08, rtol=0):
            raise ValueError("Saved starts do not reproduce the measured conditional likelihood")
        np.savez_compressed(
            work / "states.npz", frame_id=actual, columns=STATE_COLUMNS,
            draws=result["samples"], best=result["chain_best_states"],
            acceptance=result["acceptance"], initial_score=result["initial_score"],
        )
        print(f"{stream} chunk {chunk} lane {lane}: {len(actual)} fitted discovery frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "refit", "publish"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--stream", choices=("A", "B"))
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    release = InputRelease()
    if args.stage in ("prepare", "refit") and args.stream is None:
        parser.error("--stream is required for prepare and refit")
    if args.stage == "prepare":
        (root / args.stream).mkdir(exist_ok=True)
        prepare(root, args.stream, release)
    elif args.stage == "refit":
        refit(root, args.stream, release, args.task, args.pilot)
    else:
        from .mode_release import run_release
        run_release(root, release)


if __name__ == "__main__":
    main()
