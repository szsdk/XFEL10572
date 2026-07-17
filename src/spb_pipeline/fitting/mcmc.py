"""JobHelper-compatible MCMC fitting over selected sparse EMC patterns."""

from __future__ import annotations

from typing import Literal

import emcfile
from job_helper import JobArgBase
from loguru import logger
import mc_spi
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from spb_pipeline.reconstruction.database import BIN1_PIXELS, BIN4_PIXELS, EMCDatabase

from .models import (  # noqa: F401 - registers serialized models
    FiveFoldBipyramid,
    GeneralizedBipyramid,
)


class EMCFrameSelection(BaseModel):
    """Self-contained, ordered selection from the beamtime EMC database."""

    model_config = ConfigDict(extra="forbid")
    database_fn: str
    emc_dir: str
    frame_id_fn: str
    frame_id_column: str = "frame_id"
    bin: Literal[1, 4] = 4

    def frame_ids(self) -> pl.DataFrame:
        frame_ids = pl.read_parquet(
            self.frame_id_fn, columns=[self.frame_id_column]
        ).rename({self.frame_id_column: "frame_id"})
        if frame_ids["frame_id"].null_count():
            raise ValueError(f"{self.frame_id_fn} contains null frame IDs")
        if frame_ids["frame_id"].n_unique() != frame_ids.height:
            raise ValueError(f"{self.frame_id_fn} contains duplicate frame IDs")
        return frame_ids

    def data(self, pixel_selection=slice(None)):
        index = pl.read_parquet(self.database_fn)
        num_pixels = {1: BIN1_PIXELS, 4: BIN4_PIXELS}[self.bin]
        base_dir = self.emc_dir if self.bin == 1 else f"{self.emc_dir}/bin4"
        database = EMCDatabase(base_dir, num_pixels, index)
        return database.query(self.frame_ids())[:, pixel_selection]


class MCMCJobArgs(JobArgBase):
    """Arguments for one independently fitted frame chunk."""

    model_config = ConfigDict(ser_json_inf_nan="constants")
    detector_fn: str
    pattern: EMCFrameSelection
    mcmc_model: mc_spi.ParamModel
    output_fn: str
    input_fn: str | None = None
    num_steps: int = 2000
    samples_per_step: int = 512
    log_step: int = 100
    metric: Literal["Pearson", "Poisson"] = "Poisson"
    backend: Literal["cpu", "gpu"] = "gpu"

    def read(self) -> tuple[emcfile.Detector, np.ndarray]:
        logger.info("Reading detector {}", self.detector_fn)
        detector = emcfile.detector(self.detector_fn)
        good = detector.mask == emcfile.PixelType.GOOD
        frame_count = self.pattern.frame_ids().height
        logger.info("Reading {} selected frames", frame_count)
        patterns = np.asarray(
            self.pattern.data(good).todense(), dtype=np.float32
        ).reshape(frame_count, -1)
        logger.info(
            "Read patterns {} using {} good pixels", patterns.shape, int(good.sum())
        )
        return detector[good], patterns

    def fitting_args(self) -> mc_spi.Args:
        detector, patterns = self.read()
        return mc_spi.Args(
            detector=detector,
            patterns=patterns,
            init_model=self.mcmc_model,
            input_fn=self.input_fn,
            output_fn=self.output_fn,
            num_steps=self.num_steps,
            samples_per_step=self.samples_per_step,
            log_step=self.log_step,
            metric=self.metric,
            backend=self.backend,
        )

    def run(self) -> None:
        self.fitting_args().run()
