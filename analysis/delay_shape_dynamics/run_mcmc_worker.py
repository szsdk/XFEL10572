"""GPU MCMC worker over coherent detector annulus r in [r_min, r_max]."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import emcfile as ef
from loguru import logger
import mc_spi
import numpy as np
import polars as pl

from analysis.delay_shape_dynamics.deformable_model import (
    build_deformable_bipyramid_composer,
    build_unclipped_fivefold_composer,
)
from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.db import open_databases
from spb_pipeline.fitting.models import X_RAY_WAVELENGTH_NM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunk_parquet", type=Path)
    parser.add_argument("output_parquet", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", choices=("fivefold_unclipped", "deformable"), required=True)
    parser.add_argument("--preset", choices=("bp30_100", "bp20_70"), default="bp30_100")
    parser.add_argument("--r-min", type=float, default=31.0)
    parser.add_argument("--r-max", type=float, default=250.0)
    parser.add_argument("--num-steps", type=int, default=1500)
    parser.add_argument("--samples-per-step", type=int, default=512)
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    det_full = ef.detector(cfg.reconstruction_detector_file)
    ewald_rad = float(det_full.ewald_rad)
    r_px = np.linalg.norm(det_full.coor, axis=1)
    keep_pix = (det_full.mask == ef.PixelType.GOOD) & (r_px >= args.r_min) & (r_px <= args.r_max)
    det = det_full[keep_pix]

    chunk_df = pl.read_parquet(args.chunk_parquet)
    _, _, bin4_db = open_databases(cfg)
    patterns = np.asarray(
        bin4_db.query(chunk_df.select("frame_id"))[:, keep_pix].todense(),
        dtype=np.float32,
    ).reshape(chunk_df.height, -1)
    logger.info(
        "Loaded {} frames x {} coherent GOOD pixels (r=[{}, {}]) in {:.1f}s",
        patterns.shape[0],
        patterns.shape[1],
        args.r_min,
        args.r_max,
        time.time() - t0,
    )

    if args.preset == "bp30_100":
        l_bounds, l_init = (35.0, 128.0), 74.0
        d_bounds, d_init = (16.0, 56.0), 29.5
    else:
        l_bounds, l_init = (24.0, 96.0), 54.0
        d_bounds, d_init = (12.0, 44.0), 21.5

    if args.model == "fivefold_unclipped":
        init_model = build_unclipped_fivefold_composer(
            length_bounds_nm=l_bounds,
            length_init_nm=l_init,
            diam_bounds_nm=d_bounds,
            diam_init_nm=d_init,
            wavelength_nm=X_RAY_WAVELENGTH_NM,
            ewald_radius=ewald_rad,
        )
    else:
        init_model = build_deformable_bipyramid_composer(
            length_bounds_nm=l_bounds,
            length_init_nm=l_init,
            radius_bounds_nm=(0.5 * d_bounds[0], 0.5 * d_bounds[1]),
            radius_init_nm=0.5 * d_init,
            segments_per_half=3,
            wavelength_nm=X_RAY_WAVELENGTH_NM,
            ewald_radius=ewald_rad,
        )

    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    mc_args = mc_spi.Args(
        detector=det,
        patterns=patterns,
        init_model=init_model,
        output_fn=str(args.output_parquet),
        num_steps=args.num_steps,
        samples_per_step=args.samples_per_step,
        log_step=max(1, min(200, args.num_steps)),
        metric="Poisson",
        backend=args.backend,
    )
    mc_args.run()
    logger.info("Finished {} in {:.1f}s -> {}", args.model, time.time() - t0, args.output_parquet)


if __name__ == "__main__":
    main()
