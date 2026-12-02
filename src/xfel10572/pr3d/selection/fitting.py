"""Fit discovery chunks and export conditional likelihood and posterior diagnostics."""

from pathlib import Path

import cupy as cp
import emcfile as ef
import numpy as np
import polars as pl
from scipy.spatial.transform import Rotation

from .mcmc import fit_counts, split_rhat
from .model import Likelihood
from .provenance import HERE, binding, publish, verify

MODEL_KEYS = (
    "wavelength_nm", "length_nm", "diameter_nm", "tip_ratios", "log10_background",
    "reference_diameter_fraction", "fft_grid", "fft_real_samples_per_length",
    "search_templates", "chains", "warmup", "draws", "thin",
)
SOURCES = [HERE / name for name in ("fitting.py", "mcmc.py", "model.py", "forward.cu")]


def axes(quats):
    return Rotation.from_quat(quats.reshape(-1, 4)).as_matrix()[:, :, 2].reshape(
        *quats.shape[:-1], 3
    )


def baseline_likelihood(counts, detector):
    """Frame-specific radial exposure-weighted null, for descriptive fit gain."""
    ring = np.digitize(np.linalg.norm(detector.coor, axis=1), np.linspace(40, 240, 17)[1:-1])
    out = np.zeros(len(counts))
    totals = counts.sum(axis=1)
    for i in np.unique(ring):
        within = ring == i
        n = counts[:, within].sum(axis=1)
        probability = (n + 0.5) / (totals + 0.5*16)
        out += n * np.log(probability / detector.factor[within].sum())
    return out


def describe(fit, counts, measured, model, missing):
    samples = fit["samples"]
    orientation = axes(fit["quats"])
    unoriented = orientation * np.where(orientation[:, 2] >= 0, 1, -1)[:, None]
    sampled_axes = axes(samples[..., 3:7])
    angles = np.rad2deg(np.arccos(
        np.clip(np.abs(np.einsum("fcki,fi->fck", sampled_axes, orientation)), 0, 1)
    ))
    winning = np.arange(len(counts)), fit["winner"]
    winner_params = samples[winning][..., :3]
    size_quantiles = np.quantile(winner_params, [0.05, 0.50, 0.95], axis=1)
    score_gap = fit["best_score"][:, None] - fit["chain_best_score"]
    chain_near = score_gap <= 12
    log_floor = fit["params"][:, 2]
    uniform = -np.log(measured.factor.sum()) * counts.sum(axis=1)
    background = 10**log_floor
    coherent = fit["norm"] - background * measured.factor.sum()

    missing_model = Likelihood(
        missing.coor, missing.factor, model.config, measured.ewald_rad,
        table=(model.table, model.pitch)
    )
    masked = (
        missing_model.predicted_rates(fit["params"], fit["quats"], fit["tip"])
        @ missing_model.exposure
    ).get() - background * missing.factor.sum()
    mask_loss = np.clip(masked / (coherent + masked), 0, 1)
    rhat_size = split_rhat(samples[..., :2])
    rhat_polar = split_rhat(np.abs(sampled_axes[..., 2]))
    tip_value = model.tip_ratios[fit["tip"]]
    photons = counts.sum(axis=1)

    values = {
        "length_nm": fit["params"][:, 0], "diameter_nm": fit["params"][:, 1],
        "tip_diameter_nm": fit["params"][:, 1] * tip_value,
        "tip_ratio": tip_value, "log10_background": log_floor,
        "fitted_background_fraction": background * measured.factor.sum() / fit["norm"],
        "axis_x": unoriented[:, 0], "axis_y": unoriented[:, 1], "axis_z": unoriented[:, 2],
        "axis_azimuth_deg_mod180": np.rad2deg(np.arctan2(unoriented[:, 1], unoriented[:, 0])) % 180,
        "fit_quaternion_xyzw": fit["quats"], "fit_support_photons": photons,
        "coarse_log_likelihood_no_exposure": fit["coarse"],
        "best_log_likelihood_no_exposure": fit["best_score"],
        "gain_uniform_per_photon": (fit["best_score"] - uniform) / photons,
        "gain_radial_per_photon": (fit["best_score"] - baseline_likelihood(counts, measured)) / photons,
        "predicted_signal_mask_loss": mask_loss,
        "fitted_count_scale": photons / fit["norm"],
        "chain_acceptance_min": fit["acceptance"].min(axis=1),
        "chain_acceptance_mean": fit["acceptance"].mean(axis=1),
        "chains_within_12_log_likelihood": chain_near.sum(axis=1),
        "rhat_length": rhat_size[:, 0],
        "rhat_diameter": rhat_size[:, 1],
        "rhat_axis_z": rhat_polar,
        "axis_q90_deg_winning_chain": np.quantile(angles[winning], 0.9, axis=1),
        "axis_q90_deg_all_chains": np.quantile(angles.reshape(len(counts), -1), 0.9, axis=1),
    }
    for q, label in enumerate(("p05", "p50", "p95")):
        values[f"length_{label}_nm_winning_chain"] = size_quantiles[q, :, 0]
        values[f"diameter_{label}_nm_winning_chain"] = size_quantiles[q, :, 1]
    return values


def run_fit(args, conf, release, root, chunk_rows):
    candidates = root / ("candidates-pilot" if args.pilot else "candidates")
    verify(candidates)
    rows = pl.read_parquet(candidates / "fit_candidates.parquet")
    chunks = 1 if args.pilot else conf["fit_chunks"]
    rows = chunk_rows(rows, args.chunk, chunks)
    config = {k: conf[k] for k in MODEL_KEYS}
    if args.pilot:
        config.update(search_templates=4096, warmup=160, draws=240)
    seed = conf["seed"] + (args.stream == "B") * 104729 + 101 * args.chunk
    expected = binding(
        "fit", release, dict(model=config, seed=seed, chunks=chunks, pilot=args.pilot),
        args.stream, args.chunk, SOURCES, [candidates],
    )
    dest = root / ("fit-pilot-000" if args.pilot else f"fit-{args.chunk:03d}")
    with publish(dest, expected) as work:
        if work is None:
            return
        source = release.open("discovery", args.stream, radius=(40, 240))
        sparse, detector, ids = source.read(rows)
        counts = sparse.tocsr().toarray()
        full = ef.detector(release.artifact("detector.h5"), normalize=False)
        radii = np.linalg.norm(full.coor, axis=1)
        missed = (radii >= 40) & (radii <= 240) & (full.mask != 0)
        if not missed.any():
            raise ValueError("Stored geometry has no missing annular sites")
        missing = full[missed]
        model = Likelihood(detector.coor, detector.factor, config, detector.ewald_rad)
        result = fit_counts(model, counts, seed)
        diagnostics = describe(result, counts, detector, model, missing)
        pl.DataFrame({"frame_id": ids, **diagnostics}).write_parquet(work / "fit.parquet")
        np.savez_compressed(
            work / "posterior.npz", frame_id=ids, draws=result["samples"],
            columns=np.array(["length_nm", "diameter_nm", "log10_background",
                              "qx", "qy", "qz", "qw", "tip_index", "log_likelihood"]),
            best_chain=result["winner"], acceptance=result["acceptance"],
            chain_best_log_likelihood=result["chain_best_score"],
        )
        print(f"Fitted {len(ids)} bp30 frames on {detector.num_pix} measured pixels", flush=True)
