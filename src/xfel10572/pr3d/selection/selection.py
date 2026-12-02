"""Audit fitted coverage and select reproducible seeds without raw score gates."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from xfel10572.pr3d.inputs import FRAME_KEYS, sha256
from .provenance import HERE, RECEIPT, binding, publish, verify

ANGLE = ("axis_x", "axis_y", "axis_z")
WIDTHS = {
    "length": "max_length_interval_nm",
    "diameter": "max_diameter_interval_nm",
}
WIDE_COLUMNS = [
    "length_nm", "diameter_nm", "tip_diameter_nm", *ANGLE, "axis_azimuth_deg_mod180",
    "gain_radial_per_photon", "predicted_signal_mask_loss", "fitted_background_fraction",
    "best_log_likelihood_no_exposure", "axis_q90_deg_winning_chain",
    "axis_q90_deg_all_chains", "chain_acceptance_min", "rhat_length", "rhat_diameter",
    "rhat_axis_z",
    *(f"{name}_{q}_nm_winning_chain" for name in WIDTHS for q in ("p05", "p50", "p95")),
]


def fit_table(paths, manifest_digest, candidate_digest):
    for path in paths:
        data = json.loads((path / RECEIPT).read_text())["binding"]
        if (data["input_manifest"] != manifest_digest
            or data["upstream"] != {"candidates": candidate_digest}):
            raise ValueError(f"Unmatched fit lineage at {path}")
    fits = pl.read_parquet([p / "fit.parquet" for p in paths])
    if fits["frame_id"].n_unique() != len(fits):
        raise ValueError("Repeated fitted frame ID")
    return fits


def paired_features(data, rules):
    narrow = ""
    broad = "_wide"
    axis_dot = pl.sum_horizontal(pl.col(c) * pl.col(c + broad) for c in ANGLE)
    frames = data.with_columns(
        refit_axis_change_deg=axis_dot.abs().clip(0, 1).arccos() * (180 / np.pi),
        refit_length_change_nm=(pl.col.length_nm - pl.col.length_nm_wide).abs(),
        refit_diameter_change_nm=(pl.col.diameter_nm - pl.col.diameter_nm_wide).abs(),
        polar_bin=(5 * pl.col.axis_z_wide).floor().clip(0, 4).cast(pl.Int8),
        azimuth_bin=(pl.col.axis_azimuth_deg_mod180_wide / 30).floor().clip(0, 5).cast(pl.Int8),
        photon_octave=pl.col.photons_r40_220.log(2).floor().cast(pl.Int8),
    )
    good_local = []
    for suffix in (narrow, broad):
        good_local.extend([
            pl.col("axis_q90_deg_winning_chain" + suffix) <= rules["max_local_axis_q90_deg"],
            pl.col("chain_acceptance_min" + suffix) >= rules["min_chain_acceptance"],
        ])
        for name, limit in WIDTHS.items():
            width = (pl.col(f"{name}_p95_nm_winning_chain" + suffix) -
                     pl.col(f"{name}_p05_nm_winning_chain" + suffix))
            good_local.append(width <= rules[limit])
    frames = frames.with_columns(
        good_local_mode=pl.all_horizontal(*good_local).fill_null(False),
        good_refit_agreement=pl.all_horizontal(*(
            pl.col(name) <= rules["max_" + name]
            for name in ("refit_axis_change_deg", "refit_length_change_nm",
                         "refit_diameter_change_nm")
        )).fill_null(False),
    )
    concordant = frames.filter(pl.col.good_local_mode & pl.col.good_refit_agreement)
    diameter = concordant["diameter_nm_wide"].median()
    if diameter is None:
        raise ValueError("No matching physically resolved fit modes in discovery")
    lower, upper = rules["length_nm"]
    diameter_width = rules["diameter_half_width_nm"]

    def common_size(a, b):
        return pl.all_horizontal(
            pl.col.length_nm.is_between(a, b), pl.col.length_nm_wide.is_between(a, b),
            (pl.col.diameter_nm - diameter).abs() <= diameter_width,
            (pl.col.diameter_nm_wide - diameter).abs() <= diameter_width,
        ).fill_null(False)

    result = frames.with_columns(
        good_size=common_size(lower, upper),
        good_size_tighter=common_size(lower + 4, upper - 4),
    ).with_columns(
        seed_eligible=pl.all_horizontal(
            "scheduled_fit", "good_local_mode", "good_refit_agreement", "good_size"
        )
    )
    return result, float(diameter)


def rank_seeds(frames, seed, rules, limit):
    pool = frames.filter("seed_eligible").with_columns(
        selection_hash=pl.col.frame_id.hash(seed=seed)
    )
    if not len(pool):
        raise ValueError("Seed pool is empty")
    order = (
        pool.sort("photons_r40_220", "selection_hash", "frame_id")
        .with_columns(
            photon_quartile=(
                (pl.col.frame_id.cum_count().over("polar_bin")-1)
                * 4 / pl.len().over("polar_bin")
            ).floor().cast(pl.Int8)
        )
        .sort("selection_hash", "frame_id")
        .with_columns(
            cell_rank=pl.col.frame_id.cum_count().over(
                "polar_bin", "azimuth_bin", "photon_quartile", "model_id"
            )
        )
        .sort("cell_rank", "selection_hash", "frame_id")
        .with_columns(train_rank=pl.col.frame_id.cum_count().over("run", "train_id"))
    )
    train_pool = order.filter(pl.col.train_rank <= rules["max_frames_per_train"])
    share = rules["max_end_on_share"]
    # Set end-on capacity from observed off-axis availability and final budget.
    off = train_pool.filter(pl.col.polar_bin < 4)
    end_cap = min(int(share * limit), int(len(off) * share / (1 - share)))
    ranked = (
        train_pool.with_columns(polar_rank=pl.col.frame_id.cum_count().over("polar_bin"))
        .filter((pl.col.polar_bin < 4) | (pl.col.polar_rank <= end_cap))
        .sort("polar_rank", "selection_hash", "frame_id")
        .head(limit)
    )
    if len(ranked.filter(pl.col.polar_bin == 4)) > np.ceil(share * len(ranked)):
        # When the budget truncates a severely imbalanced pool, compute the
        # exact on-axis allowance from the actual retained off-axis rows.
        off = ranked.filter(pl.col.polar_bin < 4)
        cap = int(len(off) * share / (1-share))
        ranked = ranked.filter((pl.col.polar_bin < 4) | (pl.col.polar_rank <= cap))
    if ranked.is_empty():
        raise ValueError("Coverage rules produced an empty seed set")
    return order.select(
        "frame_id", "selection_hash", "photon_quartile", "cell_rank", "train_rank"
    ).join(
        ranked.with_row_index("selection_rank", offset=1).select("frame_id", "selection_rank"),
        on="frame_id", how="left", validate="1:1",
    )


def decision_reasons(data, rules):
    return data.with_columns(
        selected=pl.col.selection_rank.is_not_null(),
        decision=(
            pl.when(~pl.col.good_photons).then(pl.lit("photon_window"))
            .when(~pl.col.good_background).then(pl.lit("diffuse_background"))
            .when(~pl.col.good_friedel).then(pl.lit("friedel_quality"))
            .when(~pl.col.scheduled_fit).then(pl.lit("fit_budget"))
            .when(~pl.col.good_local_mode).then(pl.lit("within_mode_uncertainty"))
            .when(~pl.col.good_refit_agreement).then(pl.lit("prior_or_search_sensitivity"))
            .when(~pl.col.good_size).then(pl.lit("size_window"))
            .when(pl.col.train_rank > rules["max_frames_per_train"]).then(pl.lit("train_cap"))
            .when(pl.col.selection_rank.is_null()).then(pl.lit("coverage_budget"))
            .otherwise(pl.lit("selected"))
        )
    )


def score_audit(frames, work):
    fit = frames.filter("scheduled_fit")
    metrics = ("best_log_likelihood_no_exposure", "gain_uniform_per_photon",
               "gain_radial_per_photon")
    covariates = ("fit_support_photons", "predicted_signal_mask_loss", "axis_z")
    rows = []
    sets = [("all_fitted", fit), *(
        (f"photon_octave_{octave}", fit.filter(pl.col.photon_octave == octave))
        for octave in fit["photon_octave"].unique().sort()
    )]
    for label, group in sets:
        if len(group) < 12:
            continue
        for score in metrics:
            for covariate in covariates:
                coefficient = spearmanr(group[score], group[covariate]).statistic
                rows.append(dict(group=label, frames=len(group), score=score,
                                 covariate=covariate, spearman_rho=coefficient))
    pl.DataFrame(rows).write_csv(work / "score_bias.csv")
    fit.group_by("polar_bin", "azimuth_bin", "photon_octave").agg(
        fitted=pl.len(),
        eligible=pl.col.seed_eligible.sum(),
        selected=pl.col.selected.sum(),
        median_photons=pl.col.fit_support_photons.median(),
        median_signal_mask_loss=pl.col.predicted_signal_mask_loss_wide.median(),
        median_score_gain_radial=pl.col.gain_radial_per_photon_wide.median(),
        median_refit_axis_change=pl.col.refit_axis_change_deg.median(),
    ).sort("polar_bin", "azimuth_bin", "photon_octave").write_csv(work / "joint_coverage.csv")


def selection_summary(decisions, seed, diameter):
    fit = decisions.filter("scheduled_fit")
    select = decisions.filter("selected")
    if len(seed) != len(select):
        raise ValueError("Seed table does not match the selected decisions")
    if not np.allclose(seed["annular_count_factor"].mean(), 1, atol=1e-14):
        raise ValueError("Annular count factors do not have stream-local mean one")
    count_report = decisions.group_by("decision").len().sort("decision")
    if count_report["len"].sum() != len(decisions):
        raise ValueError("Decision accounting mismatch")

    def interval(data, column):
        return [data[column].quantile(q) for q in (0.05, 0.5, 0.95)]

    return {
        "discovery": len(decisions), "classified": decisions["model_id"].len()-decisions["model_id"].null_count(),
        "quality_eligible": decisions["eligible_quality"].sum(), "fitted": len(fit),
        "eligible_seed": decisions["seed_eligible"].sum(), "seeds": len(seed),
        "seed_runs": seed["run"].n_unique(),
        "seed_trains": seed.select(pl.struct("run", "train_id").n_unique()).item(),
        "diameter_center_nm": diameter,
        "decisions": dict(count_report.iter_rows()),
        "selected_cos_polar_bins": [select.filter(pl.col.polar_bin == i).height for i in range(5)],
        "selected_azimuth_bins": [select.filter(pl.col.azimuth_bin == i).height for i in range(6)],
        "selected_photons_r40_400_p05_median_p95": interval(select, "photons_r40_400"),
        "selected_length_nm_wide_p05_median_p95": interval(select, "length_nm_wide"),
        "selected_diameter_nm_wide_p05_median_p95": interval(select, "diameter_nm_wide"),
        "selected_refit_axis_change_deg_p05_median_p95": interval(select, "refit_axis_change_deg"),
        "selected_signal_mask_loss_p05_median_p95": interval(select, "predicted_signal_mask_loss_wide"),
        "selected_length_rhat_wide_median": select["rhat_length_wide"].median(),
        "selected_diameter_rhat_wide_median": select["rhat_diameter_wide"].median(),
        "selected_axis_rhat_wide_median": select["rhat_axis_z_wide"].median(),
        "fitted_with_historical_photon_lower_cut": fit["historical_photons"].sum(),
        "fitted_with_historical_photons_and_sbr9": fit.filter(
            pl.col.historical_photons & (pl.col.signal_background_ratio >= 9)
        ).height,
        "eligible_if_size_window_narrower_by_4_nm_at_each_end": fit.filter(
            pl.col.good_local_mode & pl.col.good_refit_agreement & pl.col.good_size_tighter
        ).height,
    }


def run_selection(args, conf, release, root, products):
    rules = conf["selection"]
    wide_root = args.output.resolve() / "wide" / args.stream
    wide_conf = json.loads((Path(args.config).parent / "wide.json").read_text())
    nominal = products(root, "fit", conf["fit_chunks"])
    wide = products(wide_root, "fit", wide_conf["fit_chunks"])
    candidates = root / "candidates"
    verify(candidates)
    input_manifest = sha256(release.path / "manifest.json")
    candidate_digest = sha256(candidates / RECEIPT)
    seed = conf["seed"] + (args.stream == "B") * 104729 + 150001
    # Both fit groups have same-named chunk files. Keep separate checksum lists.
    expected = binding(
        "select", release, dict(selection=rules, seed=seed, goal=conf["goal_seeds_per_stream"],
                                wide_receipts=[sha256(p / RECEIPT) for p in wide]),
        args.stream, 0, [Path(__file__)], [candidates, *nominal]
    )
    with publish(root / "select", expected) as work:
        if work is None:
            return
        candidate_rows = pl.read_parquet(candidates / "fit_candidates.parquet")
        features = pl.read_parquet(candidates / "discovery_features.parquet")
        left = fit_table(nominal, input_manifest, candidate_digest)
        right = fit_table(wide, input_manifest, candidate_digest)
        for table in (left, right):
            if not np.array_equal(table["frame_id"], candidate_rows["frame_id"]):
                raise ValueError("Fitted rows do not reconcile to the fixed ordered candidates")
        if not np.array_equal(left["fit_support_photons"], right["fit_support_photons"]):
            raise ValueError("The paired fits did not see the same measured counts")
        paired = left.join(right.select("frame_id", *WIDE_COLUMNS), on="frame_id",
                           suffix="_wide", validate="1:1")
        features = features.join(paired, on="frame_id", how="left", validate="1:1",
                                 maintain_order="left")
        if features.filter(pl.col.scheduled_fit & (pl.col.photons_r40_240 != pl.col.fit_support_photons)).height:
            raise ValueError("Quality counts and fit counts differ on identical support")
        frames, diameter = paired_features(features, rules)
        ranks = rank_seeds(frames, seed, rules, conf["goal_seeds_per_stream"])
        decisions = decision_reasons(
            frames.join(ranks, on="frame_id", how="left", validate="1:1", maintain_order="left"),
            rules,
        )
        selected = decisions.filter("selected")
        index = release.frames("discovery", args.stream)
        seeds = selected.select(
            *index.columns, "selection_rank",
            (pl.col.photons_r40_400 / pl.col.photons_r40_400.mean()).alias("annular_count_factor"),
            pl.lit(1.0).alias("initial_fluence"),
        )
        reconstruction_path = release.artifact(f"reconstruction_{args.stream.lower()}.parquet")
        (work / "reconstruction.parquet").write_bytes(reconstruction_path.read_bytes())
        decisions.write_parquet(work / "decisions.parquet")
        seeds.write_parquet(work / "seeds.parquet")
        score_audit(decisions, work)
        summary = selection_summary(decisions, seeds, diameter)
        summary["reconstruction_frames"] = pl.read_parquet(reconstruction_path).height
        (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)


def save_coverage_plot(a, b, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    colors = ("#7b8498", "#176d63")
    for panels_row, decisions, stream in zip(panels, (a, b), ("A", "B")):
        fit = decisions.filter("scheduled_fit")
        selected = decisions.filter("selected")
        polar, size, photons = panels_row
        for axis, column, bins, label in [
            (polar, "axis_z_wide", np.linspace(0, 1, 6), "|cos(polar angle)|"),
            (size, "length_nm_wide", np.linspace(52, 150, 21), "Wide-prior fitted length (nm)"),
            (photons, "photons_r40_400", np.geomspace(250, 30000, 25), "Measured photons, r40–400"),
        ]:
            for table, color, name in [(fit, colors[0], "All fitted"), (selected, colors[1], "Seeds")]:
                n, edges = np.histogram(table[column].to_numpy(), bins=bins)
                axis.stairs(n / len(table), edges, color=color, linewidth=1.8, label=name)
            axis.set_xlabel(label)
            axis.set_ylim(bottom=0)
            axis.grid(axis="y", alpha=0.25)
        photons.set_xscale("log")
        polar.set_ylabel(f"Stream {stream}\nFraction of frames")
    panels[0, 0].legend(frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_audit(args, conf, release, root):
    work_root = root.parent
    paths = [work_root / stream / "select" for stream in ("A", "B")]
    for path in paths:
        verify(path)
    digests = {str(p.parent.name): sha256(p / RECEIPT) for p in paths}
    synth = work_root / "fit-check"
    synth_info = verify(synth)
    for stream in ("A", "B"):
        for i in range(8):
            verify(work_root / stream / f"bounds-{i:03d}")
    expected = binding("audit", release, dict(select_receipts=digests), "A", 0,
                       [Path(__file__)], [synth])
    with publish(work_root / "release", expected) as work:
        if work is None:
            return
        inventory = pl.read_parquet(release.artifact("inventory.parquet"))
        stages = []
        seed_tables = []
        decisions = []
        summaries = {}
        for stream, path in zip(("A", "B"), paths):
            subset = pl.read_parquet(path / "decisions.parquet")
            measured = release.frames("discovery", stream)
            selected = pl.read_parquet(path / "seeds.parquet").sort("run", "emc_id")
            selected_mask = subset.filter("selected").select(FRAME_KEYS)
            assert subset.select(FRAME_KEYS).equals(measured.sort("run", "emc_id").select(FRAME_KEYS))
            assert selected.select(FRAME_KEYS).equals(selected_mask)
            reconstruction = path / "reconstruction.parquet"
            filename = f"reconstruction_{stream.lower()}.parquet"
            assert sha256(reconstruction) == release.manifest["artifacts"][filename]
            if selected.join(measured, on=list(FRAME_KEYS), how="anti").height:
                raise ValueError("Selected frame differs from its frozen measurement identity")
            stages.append(measured)
            stages.append(pl.read_parquet(reconstruction))
            seed_tables.append(selected)
            decisions.append(subset)
            totals = json.loads((path / "summary.json").read_text())
            summaries[stream] = totals
            label = stream.lower()
            selected.write_parquet(work / f"seeds_{label}.parquet")
            (work / filename).write_bytes(reconstruction.read_bytes())
            bounds = pl.read_parquet([
                work_root / stream / f"bounds-{i:03d}" / "paired.parquet" for i in range(8)
            ])
            bounds.group_by("polar").agg(
                frames=pl.len(),
                primary_length_nm=pl.col.length_nm.median(),
                wide_length_nm=pl.col.alternative_length_nm.median(),
                wide_below_70=(pl.col.alternative_length_nm < 70).sum(),
                median_axis_change_deg=pl.col.axis_change_deg.median(),
                median_log_likelihood_change=pl.col.log_likelihood_change.median(),
            ).sort("polar").write_csv(work / f"bounds_sensitivity_{label}.csv")

        # Read evaluation identities only after seed decisions have been frozen.
        evaluation = release.frames("evaluation")
        stages.append(evaluation)
        partitions = pl.concat(stages)
        train_scopes = partitions.group_by("run", "train_id").agg(
            scopes=pl.struct("partition", "stream").n_unique()
        )
        assert train_scopes["scopes"].max() == 1
        assert partitions["frame_id"].n_unique() == len(partitions)
        assert len(partitions) == inventory.filter(pl.col.partition.is_not_null()).height
        combined = pl.concat(decisions)
        audit_index = inventory.join(
            combined.select("frame_id", "decision"), on="frame_id", how="left",
            validate="1:1", maintain_order="left"
        ).with_columns(
            audit_reason=(
                pl.when(pl.col.decision.is_not_null()).then(pl.col.decision)
                .when(pl.col.excluded_asic72).then(pl.lit("confirmed_asic72_exclusion"))
                .when(pl.col.partition == "evaluation").then(pl.lit("untouched_evaluation"))
                .when(pl.col.partition == "reconstruction").then(pl.lit("reserved_reconstruction"))
                .when(pl.col.pump_laser_on.is_null()).then(pl.lit("unknown_pump_state"))
                .when(pl.col.pump_laser_on).then(pl.lit("scheduled_pump_on"))
                .otherwise(pl.lit("unexplained"))
            )
        ).drop("decision")
        if audit_index.filter(pl.col.audit_reason == "unexplained").height:
            raise ValueError("Frozen inventory does not reconcile to audited frame reasons")
        for name in ("detector.h5", "detector_bin1.h5"):
            # Publish the matched detector pair by reference to the frozen, verified bytes.
            (work / name).symlink_to(release.artifact(name))
        audit_index.write_parquet(work / "inventory_decisions.parquet")
        combined.sort("stream", "run", "emc_id").write_parquet(work / "discovery_decisions.parquet")
        pl.concat(seed_tables).sort("stream", "run", "emc_id").write_parquet(work / "seeds_union.parquet")
        save_coverage_plot(*decisions, work / "coverage.png")
        result = {
            "stage1_manifest_sha256": sha256(release.path / "manifest.json"),
            "detectors": {n: release.manifest["artifacts"][n] for n in ("detector.h5", "detector_bin1.h5")},
            "verified_inventory": len(inventory), "frozen_ground_state": len(partitions),
            "untouched_evaluation_frames": len(evaluation),
            "inventory_decisions": dict(audit_index.group_by("audit_reason").len().sort("audit_reason").iter_rows()),
            "streams": summaries,
            "synthetic_fit_check": synth_info["files"]["report.json"],
            "initial_fluence": "unit fluence per frame; optional annular count/stream seed-mean count proxy",
        }
        (work / "release.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
