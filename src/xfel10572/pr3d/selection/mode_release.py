"""Publish the bp30 discovery seed core and observed mode sensitivity."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import polars as pl
from scipy.spatial.transform import Rotation

from xfel10572.pr3d.inputs import FRAME_KEYS, sha256
from .mode_review import GAP, SOURCES, mode_summary, read_config, verified_chunks
from .provenance import RECEIPT, binding, publish, verify
from .selection import rank_seeds

RELEASE_SOURCES = [*SOURCES, Path(__file__), Path(__file__).with_name("selection.py")]


def refit_states(root, stream, release, chunks, target_ids):
    paths = verified_chunks(root / stream, "refit", 4 * chunks, release, stream)
    states = {}
    pieces = np.array_split(target_ids, chunks)
    for task, path in enumerate(paths):
        chunk, lane = divmod(task, 4)
        spec = verify(path)["binding"]
        if (spec["config"]["lane"] != lane or spec["config"]["pilot"]
            or spec["config"]["partition"] != "discovery"
            or spec["upstream"] != {"plan": sha256(root / stream / "plan" / RECEIPT)}):
            raise ValueError(f"Incorrect targeted refit lineage for {path}")
        with np.load(path / "states.npz", allow_pickle=False) as data:
            if not np.array_equal(data["frame_id"], pieces[chunk]):
                raise ValueError(f"Refit did not preserve its planned discovery identities at {path}")
            for key, peak, draws, acceptance in zip(
                data["frame_id"], data["best"], data["draws"], data["acceptance"], strict=True
            ):
                states.setdefault(int(key), []).append((peak, draws, acceptance))
    return states, paths


def chain_diagnostics(fits, score, rules):
    support, local = 0, False
    for peak, draws, accepts in fits:
        close = peak[:, 8] >= score - GAP
        support += int(close.any())
        for best, samples, accept in zip(peak[close], draws[close], accepts[close], strict=True):
            if accept < rules["min_chain_acceptance"]:
                continue
            sizes = np.quantile(samples[:, :2], [0.05, 0.95], axis=0)
            widths = sizes[1] - sizes[0]
            axis = Rotation.from_quat(samples[:, 3:7]).as_matrix()[:, :, 2]
            reference = Rotation.from_quat(best[3:7]).as_matrix()[:, 2]
            angles = np.rad2deg(np.arccos(np.clip(np.abs(axis @ reference), 0, 1)))
            local = local or bool(
                widths[0] <= rules["max_length_interval_nm"]
                and widths[1] <= rules["max_diameter_interval_nm"]
                and np.quantile(angles, 0.9) <= rules["max_local_axis_q90_deg"]
            )
    return support, local


def classify(plan, saved, fits, third, size, rules):
    new_states = [
        np.concatenate((peak, draws.reshape(-1, 9))) for peak, draws, _ in fits
    ]
    states = np.concatenate((saved, *new_states))
    summary = mode_summary(states, size, rules)
    best = states[summary["best_index"]]
    eligible_cells, cells = summary["eligible_cells"], summary["cells"]
    archive = bool(
        third is not None and not plan["archived_replay_matches"]
        and plan["archived_third_score"] >= summary["best_score"] - GAP
    )
    if archive:
        # An archived third-fit score can veto certainty even if its full state
        # could not be reproduced. Its projected azimuth is unconstrained.
        eligible = (
            size[0, 0] <= third["alternative_length_nm"] <= size[1, 0]
            and size[0, 1] <= third["alternative_diameter_nm"] <= size[1, 1]
        )
        polar = min(4, int(5 * third["alternative_abs_axis_z"]))
        possible = list(range(6 * polar, 6 * polar + 6))
        if plan["archived_third_score"] > summary["best_score"] + GAP:
            eligible_cells, cells = [], []
        cells = sorted(set(cells + possible))
        if eligible:
            eligible_cells = sorted(set(eligible_cells + possible))
    sparse_cell_agrees = len(cells) == 1 or min(cells) >= 12
    support, local = chain_diagnostics(fits, summary["best_score"], rules)
    repeated = not plan["targeted"] or (support >= 2 and local)
    if not eligible_cells:
        verdict = "no_competitive_size_eligible"
    elif (
        archive or not summary["size_all"] or not summary["geometry_agrees"]
        or not sparse_cell_agrees or not repeated
    ):
        verdict = "ambiguity_sensitivity"
    else:
        verdict = "mode_robust"
    return dict(
        frame_id=plan["frame_id"], mode_verdict=verdict,
        best_polar_bin=summary["best_cell"] // 6, best_azimuth_bin=summary["best_cell"] % 6,
        best_length_nm=float(best[0]), best_diameter_nm=float(best[1]),
        best_size_eligible=summary["best_size"], best_log_likelihood=summary["best_score"],
        size_eligible_any=bool(eligible_cells), size_eligible_all=summary["size_all"] and not archive,
        max_axis_change_deg=summary["max_axis_deg"], length_span_nm=summary["length_span_nm"],
        diameter_span_nm=summary["diameter_span_nm"], compatible_cells=cells,
        compatible_eligible_cells=eligible_cells, sparse_cell_agrees=sparse_cell_agrees,
        competitive_refit_lanes=support, local_chain_pass=local,
        archive_unresolved=archive, repeat_pass=repeated,
        likelihood_gain_over_saved=summary["best_score"] - plan["saved_best_log_likelihood"],
    )


def seed_table(rows, identity_cols, rank, source):
    return rows.sort("run", "emc_id").select(
        *identity_cols, rank.alias("selection_rank"),
        (pl.col.photons_r40_400 / pl.col.photons_r40_400.mean()).alias("annular_count_factor"),
        (pl.col.photons_r40_400 / source).alias("annular_count_factor_core_normalized"),
        pl.lit(1.0).alias("initial_fluence"),
    )


def coverage(decisions, stream):
    result = []
    for cohort, field in (("v1", "selected"), ("core", "mode_core"), ("sensitivity", "mode_sensitivity")):
        selected = decisions.filter(field)
        rows = list(selected.iter_rows(named=True))
        for polar in range(5):
            for azimuth in range(6):
                cell = 6 * polar + azimuth
                if cohort == "v1":
                    best = sum(r["polar_bin"] == polar and r["azimuth_bin"] == azimuth for r in rows)
                    lower, upper = None, None
                else:
                    best = sum(
                        r["best_size_eligible"] and r["best_polar_bin"] == polar
                        and r["best_azimuth_bin"] == azimuth for r in rows
                    )
                    lower = sum(r["size_eligible_all"] and r["compatible_cells"] == [cell] for r in rows)
                    upper = sum(cell in r["compatible_eligible_cells"] for r in rows)
                result.append(dict(
                    stream=stream, cohort=cohort, polar_bin=polar, azimuth_bin=azimuth,
                    best_size_eligible=best, all_competitive_modes=lower, any_competitive_mode=upper,
                ))
    return pl.DataFrame(result, schema_overrides={
        "all_competitive_modes": pl.Int64, "any_competitive_mode": pl.Int64,
    })


def stream_release(root, release, stream):
    old = root.with_name("bp30-v1") / stream / "select"
    old_spec = verify(old)
    plan_path = root / stream / "plan"
    plan_spec = verify(plan_path)["binding"]
    if plan_spec["upstream"] != {"select": sha256(old / RECEIPT)}:
        raise ValueError("Saved selection changed after planning")
    if old_spec["binding"]["input_manifest"] != plan_spec["input_manifest"]:
        raise ValueError("Selection plan used different frozen inputs")
    cfg = read_config("config.json")
    target = pl.read_parquet(plan_path / "fit_screen.parquet")
    size, rules = np.array(plan_spec["config"]["size_nm"]), plan_spec["config"]["rules"]
    fits, paths = refit_states(
        root, stream, release, read_config("mode_review.json")["chunks"],
        target.filter("targeted")["frame_id"].to_numpy(),
    )
    seed = cfg["seed"] + (104729 if stream == "B" else 0) + 150001
    spec = binding("mode-review-stream-release", release, dict(
        rules=rules, size_nm=size.tolist(), likelihood_gap=GAP, ranking_seed=seed,
        limit=cfg["goal_seeds_per_stream"], min_competitive_lanes=2,
    ), stream, 0, RELEASE_SOURCES, [plan_path, *paths])
    dest = root / stream / "review-release"
    with publish(dest, spec) as work:
        if work is None:
            return dest
        third = {
            r["frame_id"]: r for r in pl.read_parquet(
                plan_path / "third_replay_audit.parquet"
            ).iter_rows(named=True)
        }
        summaries = []
        with np.load(plan_path / "saved_modes.npz", allow_pickle=False) as data:
            if not np.array_equal(data["frame_id"], target["frame_id"]):
                raise ValueError("Saved mode envelope differs from screening identities")
            all_states, offsets = data["states"], data["offsets"]
            for i, row in enumerate(target.iter_rows(named=True)):
                if not row["considered"]:
                    continue
                key = row["frame_id"]
                summaries.append(classify(
                    row, all_states[offsets[i]:offsets[i+1]], fits.get(key, []),
                    third.get(key), size, rules,
                ))
        modes = pl.DataFrame(summaries, schema_overrides={"frame_id": pl.UInt64})
        original = pl.read_parquet(old / "decisions.parquet")
        decisions = original.join(
            target.join(modes, on="frame_id", how="left", validate="1:1"),
            on="frame_id", how="left", validate="1:1", maintain_order="left",
        )
        # Newly considered frames can fill stable side views or resolve an
        # original size rejection. Keep unrelated non-side-view additions out.
        admissible = (pl.col.mode_verdict == "mode_robust") & (
            pl.col.seed_eligible | (pl.col.best_polar_bin < 2) | pl.col.saved_size_flip
        )
        ranked = rank_seeds(
            decisions.filter(admissible).drop("selection_rank").with_columns(
                seed_eligible=pl.lit(True),
                polar_bin=pl.col.best_polar_bin.cast(pl.Int8),
                azimuth_bin=pl.col.best_azimuth_bin.cast(pl.Int8),
            ), seed, rules, cfg["goal_seeds_per_stream"],
        ).select("frame_id", pl.col.selection_rank.alias("core_rank"))
        decisions = decisions.join(
            ranked, on="frame_id", how="left", validate="1:1", maintain_order="left"
        ).with_columns(
            mode_core=pl.col.core_rank.is_not_null(),
            mode_sensitivity=(pl.col.mode_verdict == "ambiguity_sensitivity").fill_null(False),
            decision_v2=(
                pl.when(pl.col.core_rank.is_not_null()).then(pl.lit("mode_robust_core"))
                .when(pl.col.mode_verdict == "mode_robust").then(pl.lit("mode_robust_coverage_budget"))
                .when(pl.col.mode_verdict.is_not_null()).then(pl.col.mode_verdict)
                .otherwise(pl.col.decision)
            ),
        )
        measured = release.frames("discovery", stream).sort("run", "emc_id")
        if not measured.select(FRAME_KEYS).equals(decisions.select(FRAME_KEYS)):
            raise ValueError("Reviewed tables no longer match frozen discovery identities")
        core = decisions.filter("mode_core")
        sensitivity = decisions.filter("mode_sensitivity")
        core_mean = core["photons_r40_400"].mean()
        seed_table(core, measured.columns, pl.col.core_rank, core_mean).write_parquet(
            work / "seeds.parquet"
        )
        seed_table(
            sensitivity, measured.columns, pl.col.frame_id.cum_count().cast(pl.UInt32), core_mean
        ).write_parquet(work / "ambiguity_sensitivity.parquet")
        decisions.write_parquet(work / "decisions.parquet")
        coverage(decisions, stream).write_csv(work / "polar_azimuth_counts.csv")
        summary = dict(
            discovery_frames=measured.height, fitted_frames=target.height,
            considered_frames=modes.height, targeted_frames=len(fits), starts_per_frame=8,
            evaluated_starts=8 * len(fits),
            core_frames=core.height, sensitivity_frames=sensitivity.height,
            v1_seeds=decisions["selected"].sum(),
            v1_seeds_in_core=core["selected"].sum(),
            v1_seeds_in_sensitivity=sensitivity["selected"].sum(),
            v1_seeds_size_eligible_all=decisions.filter("selected")["size_eligible_all"].sum(),
            v1_seeds_size_eligible_any=decisions.filter("selected")["size_eligible_any"].sum(),
            v1_seeds_size_eligible_best=decisions.filter("selected")["best_size_eligible"].sum(),
            v1_seeds_outside_all_observed_sizes=decisions.filter(
                pl.col.selected & (pl.col.mode_verdict == "no_competitive_size_eligible")
            ).height,
            v1_seeds_robust_coverage_budget=decisions.filter(
                pl.col.selected & (pl.col.decision_v2 == "mode_robust_coverage_budget")
            ).height,
            core_annular_mean=core_mean,
            sensitivity_annular_mean=sensitivity["photons_r40_400"].mean(),
            archived_third_fits=len(third),
            matching_third_replays=sum(r["replay_matches"] for r in third.values()),
            disposition=dict(decisions.group_by("decision_v2").len().sort("decision_v2").iter_rows()),
        )
        (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return dest


def run_release(root, release):
    v1 = root.with_name("bp30-v1") / "release"
    verify(v1)
    stream_products = {s: stream_release(root, release, s) for s in ("A", "B")}
    upstream = {s: sha256(path / RECEIPT) for s, path in stream_products.items()}
    spec = binding(
        "mode-review-release", release,
        dict(stream_receipts=upstream, v1_release_receipt=sha256(v1 / RECEIPT),
             discovery_b=release.manifest["artifacts"]["discovery_b.parquet"]),
        "A", 0, RELEASE_SOURCES, [v1],
    )
    with publish(root / "release", spec) as work:
        if work is None:
            return
        summaries, scopes, decisions, counts = {}, [], [], []
        for stream, path in stream_products.items():
            label = stream.lower()
            scopes.append(release.frames("discovery", stream))
            reserved = release.artifact(f"reconstruction_{label}.parquet")
            if sha256(v1 / reserved.name) != sha256(reserved):
                raise ValueError("v1 and frozen reconstruction identities differ")
            shutil.copyfile(reserved, work / reserved.name)
            scopes.append(pl.read_parquet(reserved))
            for product in ("seeds", "ambiguity_sensitivity"):
                shutil.copyfile(path / f"{product}.parquet", work / f"{product}_{label}.parquet")
            decisions.append(pl.read_parquet(path / "decisions.parquet"))
            counts.append(pl.read_csv(path / "polar_azimuth_counts.csv"))
            summaries[stream] = json.loads((path / "summary.json").read_text())
        evaluation = release.frames("evaluation")
        scopes.append(evaluation)
        partitions = pl.concat(scopes)
        if partitions["frame_id"].n_unique() != len(partitions) or (
            partitions.group_by("run", "train_id").agg(
                pl.struct("partition", "stream").n_unique().alias("scope_count")
            )["scope_count"].max() != 1
        ):
            raise ValueError("Frozen streams overlap by frame or train")
        pl.concat(decisions).write_parquet(work / "discovery_decisions.parquet")
        pl.concat(counts).write_csv(work / "polar_azimuth_counts.csv")
        for detector in ("detector.h5", "detector_bin1.h5"):
            (work / detector).symlink_to(release.artifact(detector))
        report = dict(
            campaign=root.name, stage1_manifest_sha256=sha256(release.path / "manifest.json"),
            v1_release_receipt_sha256=sha256(v1 / RECEIPT), stream_receipts=upstream,
            evaluation_identities=len(evaluation), reserved_reconstruction_identities=sum(
                len(table) for table in (scopes[1], scopes[3])
            ),
            partitions_opened_for_photon_reads=["discovery A", "discovery B"],
            fluence=dict(
                initial_fluence="unit",
                annular_count_factor="r40–400 count / own cohort and stream mean",
                annular_count_factor_core_normalized="r40–400 count / same stream core mean",
            ),
            streams=summaries,
        )
        (work / "release.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
