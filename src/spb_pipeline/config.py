"""Experiment configuration separated from reusable pipeline code."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CONFIG = Path("configs/current.toml")


@dataclass(frozen=True)
class PipelineConfig:
    proposal_dir: Path
    vds_dir: Path
    detector_file: Path
    events_dir: Path
    metadata_dir: Path
    slurm_partition: str = "upex"
    slurm_max_parallel: int = 20
    slurm_time: str = "01:00:00"
    slurm_memory: str = "4G"

    @classmethod
    def from_toml(cls, path: Path) -> "PipelineConfig":
        with path.open("rb") as stream:
            values = tomllib.load(stream)
        experiment = values["experiment"]
        slurm = values.get("slurm", {})
        return cls(
            proposal_dir=Path(experiment["proposal_dir"]),
            vds_dir=Path(experiment["vds_dir"]),
            detector_file=Path(experiment["detector_file"]),
            events_dir=Path(
                experiment.get("events_dir", Path(experiment["vds_dir"]).parent / "events")
            ),
            metadata_dir=Path(
                experiment.get("metadata_dir", experiment["vds_dir"])
            ),
            slurm_partition=slurm.get("partition", "upex"),
            slurm_max_parallel=slurm.get("max_parallel", 20),
            slurm_time=slurm.get("time", "01:00:00"),
            slurm_memory=slurm.get("memory", "4G"),
        )


def load_config(path: Path | str = DEFAULT_CONFIG) -> PipelineConfig:
    return PipelineConfig.from_toml(Path(path))
