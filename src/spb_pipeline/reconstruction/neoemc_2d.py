"""CUDA multi-class 2D EMC reconstruction using NeoEMC."""

from __future__ import annotations

import argparse
from functools import partial
import os
from pathlib import Path
import tempfile
import time

import emcfile
import h5py
import numpy as np
from scipy.special import logsumexp

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config
from .detector import make_bin4_detector
from .visualize_2d import render_gallery


def result_name(runs: list[int]) -> str:
    return "_".join(f"r{run:04d}" for run in runs)


def _balance_model_posteriors(distribution, tolerance: float = 0.01) -> np.ndarray:
    """Apply per-class mixture weights to prevent irreversible empty classes."""
    logits = np.stack([item.sum_prob.data.astype("f8") for item in distribution.dists_])
    if not np.isfinite(logits).all():
        raise FloatingPointError("NeoEMC produced non-finite class likelihoods")
    target = logits.shape[1] / logits.shape[0]
    offsets = np.zeros(logits.shape[0])
    for _ in range(100):
        probabilities = np.exp(logits + offsets[:, None] - logsumexp(logits + offsets[:, None], axis=0))
        counts = probabilities.sum(axis=1)
        if np.max(np.abs(counts - target)) <= tolerance * target:
            break
        offsets += 0.5 * np.log(target / np.maximum(counts, 1e-12))
    for item, offset in zip(distribution.dists_, offsets, strict=True):
        item.sum_prob.data[:] += offset
        for matrix in item.data_:
            for row in matrix.data:
                row["value"] += offset
    return offsets


def _save_result(path: Path, models, env, iteration: int, runs: list[int]) -> None:
    import cupy as cp
    from mpi4py import MPI
    import neoemc as ne

    comm = MPI.COMM_WORLD
    if comm.rank != 0:
        return
    arrays = np.stack([cp.asnumpy(model.inten_) for model in models]).astype("f4")
    posterior = ne.get_model_posterior(env.lpd)
    probabilities = np.column_stack(posterior)
    if not np.isfinite(arrays).all() or not np.isfinite(probabilities).all():
        raise FloatingPointError("Refusing to replace checkpoint with non-finite results")
    assignments = probabilities.argmax(axis=1).astype("i2")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.stem + "_", suffix=".h5", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with h5py.File(temporary, "w") as handle:
            handle.create_dataset("models", data=arrays, compression="gzip", compression_opts=1)
            handle.create_dataset("class_probabilities", data=probabilities.astype("f4"), compression="gzip", compression_opts=1)
            handle.create_dataset("class_assignments", data=assignments, compression="gzip", compression_opts=1)
            handle.create_dataset("class_counts", data=np.bincount(assignments, minlength=len(models)))
            handle.create_dataset("runs", data=np.asarray(runs, dtype="i4"))
            handle.attrs["iteration"] = iteration
            handle.attrs["num_classes"] = len(models)
            handle.attrs["beta"] = models[0].para.beta
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def reconstruct(
    config: PipelineConfig,
    runs: list[int],
    num_classes: int = 16,
    num_iterations: int = 5,
    seed: int = 333,
    beta_start: float = 0.10,
    beta_multiplier: float = 1.10,
    beta_interval: int = 8,
    result_label: str | None = None,
) -> Path:
    import cupy as cp
    from mpi4py import MPI
    import neoemc as ne
    import neoemc.cuda as nc
    import neoemc.cuda.model as nm

    if not runs:
        raise ValueError("At least one run is required")
    if beta_start <= 0 or beta_multiplier < 1 or beta_interval < 1:
        raise ValueError("Beta schedule requires beta_start > 0, beta_multiplier >= 1, and beta_interval >= 1")
    output_dir = config.reconstruction_dir / "neoemc_2d" / (result_label or result_name(runs))
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "reconstruction.h5"
    if config.reconstruction_detector_file is None:
        detector_path = config.reconstruction_dir / "geometry" / "detector_bin4.h5"
        make_bin4_detector(config.detector_file, detector_path)
    else:
        detector_path = config.reconstruction_detector_file
        if not detector_path.is_file():
            raise FileNotFoundError(detector_path)
        if emcfile.detector(detector_path).num_pix != 16 * 128 * 32:
            raise ValueError(f"Configured reconstruction detector is not bin4: {detector_path}")
    pattern_paths = [config.emc_dir / "bin4" / f"r{run:04d}.emc" for run in runs]
    for pattern in pattern_paths:
        if not pattern.is_file():
            raise FileNotFoundError(pattern)
        header = emcfile.PatternsSOneEMC(pattern)
        if header.num_pix != 16 * 128 * 32:
            raise ValueError(f"{pattern} has {header.num_pix} pixels, expected 65536")

    data_h = ne.dataset([(path, detector_path) for path in pattern_paths], data_over_proc=True)
    for _, detector in data_h:
        emcfile.get_2ddet(detector, inplace=True)
    env = ne.misc.DotDict()
    env.data_h = data_h
    env.data = nc.to_cuda(data_h)
    env.res_stg = ne.rescaling_fluence(data_h)
    env.para = ne.misc.DotDict(update_res=True, reset_res_ratio=0.2, beta_imporve=beta_multiplier)
    env.res_updater_type = nm.UpdateRescalingFactor
    env.data_lpd = ne.photon_dataset.get_expand_dataset(env.data)
    env.photon_counts = [cp.asarray(dataset.patterns.sum(axis=1)) for dataset in data_h]

    np.random.seed(seed)
    den_size = data_h[0].detector.den_size
    models = [
        nm.Poisson(np.random.rand(den_size, den_size) * 0.1 + 1, env.res_stg, beta=beta_start)
        for _ in range(num_classes)
    ]
    comm = MPI.COMM_WORLD
    for iteration in range(num_iterations):
        started = time.monotonic()
        env.latent = [ne.inplane_quats(40 + iteration * 2)] * len(models)
        # Increase inverse temperature slowly: with the default schedule beta
        # evolves 0.10 -> 0.236 across 80 iterations, avoiding early hard
        # assignments when a large number of classes is requested.
        if iteration > 0 and iteration % beta_interval == 0:
            print(ne.improve_beta(models, iteration, env))
        print(ne.gen_lpd(models, iteration, env))
        offsets = _balance_model_posteriors(env.lpd)
        env.lpd = ne.multiple_sparse_distribution(env.lpd.dists_)
        print({"name": "balance class posteriors", "offsets": offsets.tolist()})
        print(ne.compress_model(models, iteration, env, partial(nm.compressor, merger="rotate")))
        if iteration % 5 == 2 and iteration < 20:
            print(ne.randomly_reset_res(models, iteration, env))
        if comm.rank == 0:
            print(f"Iteration {iteration + 1}/{num_iterations}: {time.monotonic() - started:.2f} s", flush=True)
        if (iteration + 1) % 5 == 0 or iteration + 1 == num_iterations:
            _save_result(output, models, env, iteration + 1, runs)
            # Keep an immutable visual record for every checkpoint, while
            # ``classes.png`` remains a convenient pointer to the newest one.
            if comm.rank == 0:
                checkpoint_image = output_dir / f"classes_iteration_{iteration + 1:04d}.png"
                render_gallery(output, checkpoint_image)
                render_gallery(output, output_dir / "classes.png")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=int, nargs="+")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--classes", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=333)
    parser.add_argument("--beta-start", type=float, default=0.10)
    parser.add_argument("--beta-multiplier", type=float, default=1.10)
    parser.add_argument("--beta-interval", type=int, default=8)
    parser.add_argument("--result-label")
    args = parser.parse_args()
    print(reconstruct(
        load_config(args.config), args.runs, args.classes, args.iterations, args.seed,
        args.beta_start, args.beta_multiplier, args.beta_interval, args.result_label,
    ))


if __name__ == "__main__":
    main()
