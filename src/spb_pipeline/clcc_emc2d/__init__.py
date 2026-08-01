"""Iterative two-dimensional EMC reconstruction and CLCC classification.

The public worker argument models live here so JobHelper can serialize their
stable dotted paths.  See the package-local README for architecture, data
contracts, output schemas, and supported command-line workflows.
"""

import glob
from pathlib import Path
from typing import Literal, Optional, Union

import emcfile as ef
import numpy as np
import polars as pl
from job_helper import JobArgBase, Slurm
from loguru import logger
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


DETECTOR_PIXEL_SPACE = "real"
GOOD_PIXEL = 0
EXCLUDED_PIXEL = 2

__all__ = [
    "DETECTOR_PIXEL_SPACE",
    "GOOD_PIXEL",
    "EXCLUDED_PIXEL",
    "detector_pixel_selection",
    "convert_detectors_to_2d",
    "PatternSelection",
    "LocalEMCHitIndices",
    "HttpEMCHitIndices",
    "EMC2DArgs",
    "ModelRange",
    "LogLikeliArgs",
]


def detector_pixel_selection(
    detector,
    minimum_detector_radius: float | None,
    maximum_detector_radius: float | None,
) -> np.ndarray:
    """Apply radial cutoffs and return pixels that remain usable."""
    radius = np.linalg.norm(detector.coor, axis=1)
    if minimum_detector_radius is not None:
        detector.mask[
            (radius < minimum_detector_radius) & (detector.mask == GOOD_PIXEL)
        ] = EXCLUDED_PIXEL
    if maximum_detector_radius is not None:
        detector.mask[radius > maximum_detector_radius] = EXCLUDED_PIXEL
    return detector.mask == GOOD_PIXEL


def convert_detectors_to_2d(
    data,
    pixel_space: Literal["real"] = DETECTOR_PIXEL_SPACE,
):
    """Convert every detector using the coordinate convention shared by EMC stages."""
    for _, detector in data:
        ef.get_2ddet(
            detector,
            pixel_space=pixel_space,
            inplace=True,
        )
    return data


class PatternSelection(BaseModel):
    hit_ids_fn: Optional[str] = None
    emc_ids_fn: Optional[str] = None
    frame_ids_fn: Optional[str] = None
    sql: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def check_mutually_exclusive(cls, values):
        fields = {"hit_ids_fn", "emc_ids_fn", "frame_ids_fn", "sql"}
        non_none_fields = [f for f in fields if values.get(f) is not None]

        if len(non_none_fields) > 1:
            raise ValueError(f"Only one of {', '.join(non_none_fields)} can be set.")
        if len(non_none_fields) == 0:
            raise ValueError(f"One of {fields} must be set.")

        return values

    def _read_selection(self) -> pl.DataFrame:
        fn = self.frame_ids_fn or self.emc_ids_fn or self.hit_ids_fn
        if fn is None:
            raise ValueError("No file-backed pattern selection was provided.")
        path = Path(fn)
        if path.suffix == ".parquet":
            df = pl.read_parquet(path)
        else:
            arr = ef.read_array(path)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError(f"{path} must contain run/emc_id pairs.")
            df = pl.DataFrame({"run": arr[:, 0], "emc_id": arr[:, 1]})
        rename = {}
        if "emcId" in df.columns and "emc_id" not in df.columns:
            rename["emcId"] = "emc_id"
        if "hitId" in df.columns and "frame_id" not in df.columns:
            rename["hitId"] = "frame_id"
        return df.rename(rename)

    def emc_df(self) -> pl.DataFrame:
        if self.sql is not None:
            raise NotImplementedError(
                "SQL selections require the old beamtime database."
            )
        df = self._read_selection()
        if "frame_id" in df.columns:
            cols = ["frame_id"]
            if {"run", "emc_id"}.issubset(df.columns):
                cols = ["run", "emc_id", "frame_id"]
            return df.select(cols)
        if not {"run", "emc_id"}.issubset(df.columns):
            raise ValueError(
                "Pattern selection must contain frame_id or run/emc_id columns."
            )
        cols = ["run", "emc_id"]
        return df.select(cols)

    def emc_ids(self):
        df = self.emc_df()
        if {"run", "emc_id"}.issubset(df.columns):
            return df.select("run", "emc_id").to_numpy().astype(np.uint32)
        import spb_pipeline.db as db

        return (
            db.emc_df.join(df.select("frame_id"), on="frame_id", maintain_order="right")
            .select("run", "emc_id")
            .to_numpy()
            .astype(np.uint32)
        )

    def hit_ids(self):
        df = self.emc_df()
        if "frame_id" in df.columns:
            return df["frame_id"].to_numpy().astype(np.uint64)
        run = df["run"].to_numpy().astype(np.uint64)
        emc_id = df["emc_id"].to_numpy().astype(np.uint64)
        return (run << np.uint64(32)) + emc_id


class LocalEMCHitIndices(BaseModel):
    emc_dir: str = "/gpfs/exfel/u/scratch/SPB/202601/p010482/emc/bin4"
    bin: int = 4
    patterns: PatternSelection

    def data(self, pidx):
        import spb_pipeline.db as db

        emc_db = {1: db.bin1_db, 4: db.bin4_db}[self.bin]
        patterns = emc_db.query(self.patterns.emc_df())
        ans = patterns[:, pidx] if pidx is not None else patterns
        logger.info(f"Loaded local EMC patterns {ans.shape}")
        return ans


class HttpEMCHitIndices(LocalEMCHitIndices):
    url: Optional[str] = None
    chunk_size: int = 1000
    api_key: Optional[str] = None

    def data(self, pidx):
        if self.url is None:
            return super().data(pidx)
        raise NotImplementedError(
            "HTTP pattern fetching is disabled in this standalone conversion. "
            "Use local EMC files through emc_dir."
        )


class _RemovedHttpEMC(BaseModel):
    pass


"""
The old beamtime package fetched patterns through an HTTP service and joined hit IDs
against xfel5682.db.hits.  This standalone copy reads selected run/emc_id pairs
from parquet and indexes the current beamtime EMC files directly.
"""


class _OldHttpEMC(BaseModel):
    pass


class _OldHttpEMCHitIndices(BaseModel):
    pass


"""
Dead old implementation intentionally kept out of the runtime path.
"""


class _LegacyPatternSelectionMethods:
    def unused(self):
        if self.sql is not None:
            raise NotImplementedError
        raise ValueError("No valid pattern selection method provided.")


class EMC2DArgs(JobArgBase):
    model_config = ConfigDict(ser_json_inf_nan="constants")
    detector_fn: str
    pattern_fn: LocalEMCHitIndices
    output_fn: str
    num_iterations: int
    models: list[int]
    # num_models: int = 4
    num_single: int = 0
    seed: int = 333
    pixel_space: Literal["real"] = DETECTOR_PIXEL_SPACE
    minimum_detector_radius: Optional[float] = Field(default=15.0, ge=0)
    maximum_detector_radius: Optional[float] = Field(default=250.0, gt=0)

    @model_validator(mode="after")
    def check_detector_radius_range(self):
        if (
            self.minimum_detector_radius is not None
            and self.maximum_detector_radius is not None
            and self.minimum_detector_radius >= self.maximum_detector_radius
        ):
            raise ValueError(
                "minimum_detector_radius must be smaller than "
                "maximum_detector_radius"
            )
        return self

    def run(self):
        from ._emc2d_run import run

        run(self)

    def script(self):
        return f"""
cd {Path().resolve()}
source /etc/profile.d/modules.sh
module load maxwell openmpi/5.0.3
export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-1}}
# {self}
uv run python -m fire spb_pipeline.clcc_emc2d EMC2DArgs from-base64 {self.to_base64()} - run"""

    def slurm(self):
        return Slurm(run_cmd=self.script())


class ModelRange(BaseModel):
    start: int
    end: int


class LogLikeliArgs(JobArgBase):
    model_config = ConfigDict(ser_json_inf_nan="constants")
    detector_fn: str
    pattern_fn: LocalEMCHitIndices
    output_fn: str
    model_files_glob: str
    models: Union[list[int], ModelRange]
    top_k: Optional[int] = None
    pixel_space: Literal["real"] = DETECTOR_PIXEL_SPACE
    minimum_detector_radius: Optional[float] = Field(
        default=15.0,
        ge=0,
        description=(
            "Exclude pixels below this radius in the detector file's native "
            "coordinate units; use None to disable the inner cutoff."
        ),
    )
    maximum_detector_radius: Optional[float] = Field(
        default=250.0,
        gt=0,
        description=(
            "Exclude pixels above this radius in the detector file's native "
            "coordinate units; use None to disable the outer cutoff."
        ),
    )
    inplane_rotations: int = Field(
        default=367,
        ge=1,
        description="Number of uniformly sampled in-plane orientations.",
    )
    beta: float = Field(
        default=1.0,
        gt=0,
        description="Inverse-temperature multiplier for Poisson likelihoods.",
    )
    parquet_compression_level: int = Field(
        default=9,
        ge=1,
        le=22,
        description="Zstandard compression level for likelihood Parquet output.",
    )

    @model_validator(mode="after")
    def check_detector_radius_range(self):
        if (
            self.minimum_detector_radius is not None
            and self.maximum_detector_radius is not None
            and self.minimum_detector_radius >= self.maximum_detector_radius
        ):
            raise ValueError(
                "minimum_detector_radius must be smaller than "
                "maximum_detector_radius"
            )
        return self

    def iter_model(self):
        if isinstance(self.models, ModelRange):
            m_ids = list(range(self.models.start, self.models.end))
        else:
            m_ids = self.models
        for df in map(pl.scan_parquet, glob.glob(self.model_files_glob)):
            ms = df.filter(pl.col.model_id.is_in(m_ids)).collect()
            yield from zip(ms["model_id"], ms["model"].to_numpy())

    def run(self):
        from ._loglikeli_run import run

        run(self)

    def script(self):
        return f"""
cd {Path().resolve()}
source /etc/profile.d/modules.sh
module load maxwell openmpi/5.0.3
export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-1}}
# {self}
uv run python -m fire spb_pipeline.clcc_emc2d LogLikeliArgs from-base64 {self.to_base64()} - run"""

    def slurm(self):
        return Slurm(run_cmd=self.script())
