"""Multiple-chain parametric posterior and diagnostics for size and polar axis."""

import cupy as cp
import numpy as np
from scipy.spatial.transform import Rotation

from .model import Likelihood


def split_rhat(values):
    """Classical split R-hat, retaining unidentifiable or constant dimensions."""
    n = values.shape[2] // 2
    pairs = np.concatenate((values[:, :, :n], values[:, :, -n:]), axis=1)
    within = pairs.var(axis=2, ddof=1).mean(axis=1)
    between = n * pairs.mean(axis=2).var(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.sqrt(((n-1)*within/n + between/n) / within)
    return np.where((within == 0) & (between == 0), 1.0, result)


def fit_counts(likelihood: Likelihood, counts, seed, starts=None):
    """Warm multiple starts, then sample a fixed symmetric MH proposal."""
    config = likelihood.config
    n_frames = len(counts)
    n_chains = config["chains"]
    data = cp.asarray(counts, dtype=cp.float32, order="C")
    photons = data.sum(axis=1)
    if not bool(cp.all(photons > 0)):
        raise ValueError("Cannot fit an empty diffraction frame")
    frames = cp.repeat(cp.arange(n_frames, dtype=cp.int32), n_chains)
    if starts is None:
        params, quats, tip, coarse = likelihood.global_search(data, photons, seed)
    else:
        starts = np.asarray(starts, dtype=np.float64)
        if starts.shape != (n_frames, n_chains, 8) or not np.isfinite(starts).all():
            raise ValueError("Expected finite length, diameter, background, quaternion and tip starts")
        flat = starts.reshape(-1, 8)
        params, quats = flat[:, :3].copy(), flat[:, 3:7].copy()
        tip = flat[:, 7].astype(np.int32)
        if np.any((tip != flat[:, 7]) | (tip < 0) | (tip >= len(likelihood.tip_ratios))):
            raise ValueError("Invalid starting tip index")
        limit = np.asarray([likelihood.length, likelihood.diameter, likelihood.background])
        if np.any((params < limit[:, 0]) | (params > limit[:, 1])):
            raise ValueError("Starting parameters outside the model bounds")
        coarse = None
    score, total = likelihood.scores(data, photons, frames, params, quats, tip)
    initial_score = score.reshape(n_frames, n_chains).copy()
    best = score.copy()
    best_params, best_quats, best_tip, best_total = (
        params.copy(), quats.copy(), tip.copy(), total.copy()
    )
    rng = np.random.default_rng(seed)
    n_steps = config["warmup"] + config["draws"]
    n_states = len(params)
    limit = np.asarray([likelihood.length, likelihood.diameter, likelihood.background])
    accepted = np.zeros(n_states, dtype=np.int32)
    draws = []
    scale = np.repeat(np.clip(np.sqrt(900 / counts.sum(axis=1)), 0.4, 1.8), n_chains)
    for step in range(n_steps):
        warmup = step < config["warmup"]
        progress = step / config["warmup"] if warmup else 1.0
        cool = max(0.0, 1.0 - progress)
        temperature = 1.0 + 5.0 * cool**2
        broad = np.where(rng.random(n_states) < 0.14, 3.2, 1.0)
        width = scale * broad * (1 + 1.5 * cool)
        move = rng.integers(0, 5, n_states)
        trial = params.copy()
        for dimension, std in enumerate((1.6, 0.85, 0.24)):
            select = (move == dimension) | (move == 4)
            trial[select, dimension] += rng.normal(size=select.sum()) * width[select] * std
        turn = (move == 3) | (move == 4)
        rotation = rng.normal(size=(n_states, 3)) * (turn * width * 0.022)[:, None]
        proposed_quats = (Rotation.from_rotvec(rotation) * Rotation.from_quat(quats)).as_quat()
        proposed_tip = tip.copy()
        jump = (move == 4) & (rng.random(n_states) < 0.45)
        proposed_tip[jump] = rng.integers(len(likelihood.tip_ratios), size=jump.sum())
        valid = np.all((trial >= limit[:, 0]) & (trial <= limit[:, 1]), axis=1)
        trial[~valid] = params[~valid]
        proposed_score, proposed_total = likelihood.scores(
            data, photons, frames, trial, proposed_quats, proposed_tip
        )
        if not np.isfinite(proposed_score).all():
            raise ValueError("Nonfinite MCMC profile likelihood")
        better = valid & (proposed_score > best)
        best[better], best_total[better] = proposed_score[better], proposed_total[better]
        best_params[better] = trial[better]
        best_quats[better] = proposed_quats[better]
        best_tip[better] = proposed_tip[better]
        accept = valid & (np.log(rng.random(n_states)) < (proposed_score - score) / temperature)
        params[accept], quats[accept], tip[accept] = (
            trial[accept], proposed_quats[accept], proposed_tip[accept]
        )
        score[accept], total[accept] = proposed_score[accept], proposed_total[accept]
        if not warmup:
            accepted += accept
            if (step - config["warmup"] + 1) % config["thin"] == 0:
                draws.append(np.column_stack((params, quats, tip, score)))

    samples = np.stack(draws, axis=1).reshape(n_frames, n_chains, len(draws), 9)
    picked = best.reshape(n_frames, n_chains).argmax(axis=1)
    winner = np.arange(n_frames)*n_chains + picked
    return {
        "samples": samples.astype(np.float32), "coarse": coarse,
        "params": best_params[winner], "quats": best_quats[winner], "tip": best_tip[winner],
        "best_score": best[winner], "norm": best_total[winner],
        "chain_best_score": best.reshape(n_frames, n_chains),
        "chain_best_states": np.column_stack((best_params, best_quats, best_tip, best)).reshape(
            n_frames, n_chains, 9
        ),
        "initial_score": initial_score,
        "acceptance": (accepted / config["draws"]).reshape(n_frames, n_chains),
        "winner": picked,
    }
