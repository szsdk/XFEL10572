"""Single-model, fluence-aware bin-4 3D EMC reconstruction with NeoEMC."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
import time

import h5py
import numpy as np
import polars as pl

from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config
from spb_pipeline.db import open_databases


def _selection(selection_path: Path) -> tuple[pl.DataFrame, np.ndarray]:
    assignments = pl.read_parquet(selection_path)
    required = {"hit_id", "fluence_scale"}
    missing = required - set(assignments.columns)
    if missing:
        raise ValueError(f"{selection_path} is missing columns: {sorted(missing)}")
    frames = assignments.select(
        pl.col("hit_id").cast(pl.UInt64).alias("frame_id"),
        pl.col("fluence_scale").cast(pl.Float64),
    )
    if frames["frame_id"].n_unique() != frames.height:
        raise ValueError(f"{selection_path} contains duplicate hit_id values")
    fluence = frames["fluence_scale"].to_numpy()
    if not np.isfinite(fluence).all() or np.any(fluence <= 0):
        raise ValueError("fluence_scale must be finite and strictly positive")
    # Intensity and fluence have a global scale degeneracy.  Preserve the CLCC
    # relative fluence estimates while conventionally setting their mean to one.
    return frames, fluence / fluence.mean()


def _write_checkpoint(
    output: Path,
    *,
    intensity: np.ndarray,
    frame_ids: np.ndarray,
    initial_fluence: np.ndarray,
    final_fluence: np.ndarray,
    iteration: int,
    beta: float,
    detector_path: Path,
    selection_path: Path,
    coordinate_scale: float,
    radial_range: tuple[float, float],
) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.stem}_", suffix=".h5", dir=output.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with h5py.File(temporary, "w") as handle:
            handle.create_dataset("intensity", data=intensity.astype("f4"), compression="gzip", compression_opts=1)
            handle.create_dataset("frame_id", data=frame_ids)
            handle.create_dataset("fluence_initial", data=initial_fluence.astype("f4"))
            handle.create_dataset("fluence_final", data=final_fluence.astype("f4"))
            handle.attrs["iteration"] = iteration
            handle.attrs["beta"] = beta
            handle.attrs["detector_file"] = str(detector_path)
            handle.attrs["selection_file"] = str(selection_path)
            handle.attrs["fluence_normalization"] = "mean(fluence_initial) = 1"
            handle.attrs["coordinate_scale"] = coordinate_scale
            handle.attrs["minimum_detector_radius"] = radial_range[0]
            handle.attrs["maximum_detector_radius"] = radial_range[1]
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def reconstruct(
    config: PipelineConfig,
    selection_path: Path,
    *,
    result_label: str,
    iterations: int = 20,
    beta_start: float = 0.03,
    beta_multiplier: float = 1.5,
    beta_interval: int = 5,
    quaternion_division: int = 4,
    quaternion_division_improve_interval: int = 10,
    fluence_update_after: int = 5,
    minimum_detector_radius: float = 40.0,
    maximum_detector_radius: float = 400.0,
    grid_extent: int = 257,
    seed: int = 333,
) -> Path:
    """Reconstruct one 3D intensity model from CLCC-selected bin-4 patterns."""
    import cupy as cp
    from mpi4py import MPI
    import emcfile
    import neoemc as ne
    import neoemc.cuda as nc
    import neoemc.cuda.model as nm

    if iterations < 1 or beta_start <= 0 or beta_multiplier < 1 or beta_interval < 1:
        raise ValueError("Invalid iteration or beta schedule")
    if (
        quaternion_division < 1
        or quaternion_division_improve_interval < 1
        or fluence_update_after < 0
        or grid_extent < 33
    ):
        raise ValueError("Invalid orientation sampling, grid extent, or fluence-update iteration")
    if not 0 <= minimum_detector_radius < maximum_detector_radius:
        raise ValueError("Detector radii must satisfy 0 <= minimum < maximum")
    if config.reconstruction_detector_file is None:
        raise ValueError("experiment.reconstruction_detector_file is required for bin-4 3D EMC")
    detector_path = config.reconstruction_detector_file
    if not detector_path.is_file():
        raise FileNotFoundError(detector_path)

    selection_path = Path(selection_path).resolve()
    frames, initial_fluence = _selection(selection_path)
    _, _, bin4_database = open_databases(config)
    patterns = bin4_database.query(frames.select("frame_id"))
    source_detector = emcfile.detector(detector_path)
    if patterns.num_data != frames.height:
        raise ValueError("Not every selected frame was loaded from the bin-4 EMC database")
    if patterns.num_pix != source_detector.num_pix:
        raise ValueError(
            f"Pattern/detector pixel mismatch: {patterns.num_pix} != {source_detector.num_pix}"
        )
    radii = np.linalg.norm(source_detector.coor, axis=1)
    retained_pixels = (
        (source_detector.mask == emcfile.PixelType.GOOD)
        & (radii >= minimum_detector_radius)
        & (radii <= maximum_detector_radius)
    )
    if retained_pixels.sum() < 100:
        raise ValueError("The requested radial range retains too few bin-4 pixels")
    cropped = source_detector[retained_pixels]
    # NeoEMC indexes a cubic intensity array in detector-coordinate pixels.
    # The physical bin-4 geometry spans 1685 voxels, which would require a
    # 21-GB float32 cube.  Crop to the same 40--400 radial range used for the
    # CLCC likelihood and scale coordinates plus Ewald radius together.  This
    # preserves the curved-Ewald geometry while fitting a 255^3 low-resolution
    # exploratory volume (``grid_extent=257`` includes two interpolation cells).
    transverse_extent = float(np.abs(cropped.coor[:, :2]).max())
    coordinate_scale = (grid_extent - 4) / (2 * transverse_extent)
    detector = emcfile.Detector(
        cropped.coor * coordinate_scale,
        cropped.factor,
        cropped.mask,
        cropped.detd * coordinate_scale,
        cropped.ewald_rad * coordinate_scale,
    )
    patterns = patterns[:, retained_pixels]

    output_dir = config.reconstruction_dir / "neoemc_3d" / result_label
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "reconstruction.h5"
    snapshot = output_dir / "selection.parquet"
    if snapshot.exists():
        existing = pl.read_parquet(snapshot)
        if not existing.equals(frames):
            raise FileExistsError(f"Refusing to replace a different selection: {snapshot}")
    else:
        frames.write_parquet(snapshot, compression="zstd", compression_level=3)

    data_h = ne.dataset([patterns], [detector], data_over_proc=False)
    env = ne.misc.DotDict()
    env.data_h = data_h
    env.data = nc.to_cuda(data_h)
    env.res_stg = ne.rescaling_fluence([initial_fluence], data_over_proc=False)
    env.para = ne.misc.DotDict(beta_imporve=beta_multiplier, update_res=False)
    env.res_updater_type = nm.UpdateRescalingFactor
    env.data_lpd = ne.photon_dataset.get_expand_dataset(env.data)
    env.photon_counts = [cp.asarray(data_h[0].patterns.sum(axis=1))]

    rng = np.random.default_rng(seed)
    den_size = detector.den_size
    model = nm.Poisson(
        rng.random((den_size, den_size, den_size), dtype=np.float32) * 0.1 + 1,
        env.res_stg,
        beta=beta_start,
    )
    models = [model]
    comm = MPI.COMM_WORLD
    frame_ids = frames["frame_id"].to_numpy()
    for iteration in range(iterations):
        started = time.monotonic()
        orientation_division = quaternion_division + (
            iteration // quaternion_division_improve_interval
        )
        env.latent = [ne.cell600_quats(orientation_division)]
        if iteration and iteration % beta_interval == 0:
            print(ne.improve_beta(models, iteration, env), flush=True)
        # Keep the supplied CLCC fluence factors fixed during the low-beta
        # burn-in, then refine the relative factors in the standard NeoEMC way.
        env.para.update_res = iteration >= fluence_update_after
        print(ne.gen_lpd(models, iteration, env), flush=True)
        print(ne.compress_model(models, iteration, env, nm.compressor), flush=True)
        if comm.rank == 0:
            print(
                f"Iteration {iteration + 1}/{iterations}: "
                f"beta={model.para.beta:.5g}; qdiv={orientation_division}; "
                f"{time.monotonic() - started:.1f} s",
                flush=True,
            )
            if (iteration + 1) % 5 == 0 or iteration + 1 == iterations:
                _write_checkpoint(
                    output,
                    intensity=cp.asnumpy(model.inten_),
                    frame_ids=frame_ids,
                    initial_fluence=initial_fluence,
                    final_fluence=np.concatenate(list(env.res_stg)),
                    iteration=iteration + 1,
                    beta=model.para.beta,
                    detector_path=detector_path,
                    selection_path=selection_path,
                    coordinate_scale=coordinate_scale,
                    radial_range=(minimum_detector_radius, maximum_detector_radius),
                )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--label", required=True)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--beta-start", type=float, default=0.03)
    parser.add_argument("--beta-multiplier", type=float, default=1.5)
    parser.add_argument("--beta-interval", type=int, default=5)
    parser.add_argument("--quaternion-division", type=int, default=4)
    parser.add_argument("--quaternion-division-improve-interval", type=int, default=10)
    parser.add_argument("--fluence-update-after", type=int, default=5)
    parser.add_argument("--minimum-detector-radius", type=float, default=40.0)
    parser.add_argument("--maximum-detector-radius", type=float, default=400.0)
    parser.add_argument("--grid-extent", type=int, default=257)
    parser.add_argument("--seed", type=int, default=333)
    args = parser.parse_args()
    print(
        reconstruct(
            load_config(args.config), args.selection, result_label=args.label,
            iterations=args.iterations, beta_start=args.beta_start,
            beta_multiplier=args.beta_multiplier, beta_interval=args.beta_interval,
            quaternion_division=args.quaternion_division,
            quaternion_division_improve_interval=args.quaternion_division_improve_interval,
            fluence_update_after=args.fluence_update_after,
            minimum_detector_radius=args.minimum_detector_radius,
            maximum_detector_radius=args.maximum_detector_radius,
            grid_extent=args.grid_extent, seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
