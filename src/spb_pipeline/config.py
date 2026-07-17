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
    emc_dir: Path
    reconstruction_dir: Path
    reconstruction_detector_file: Path | None = None
    run_info_file: Path | None = None
    run_database_file: Path | None = None
    adu_per_photon: float = 1.0
    event_modules: tuple[int, ...] = (3, 4, 8, 15)
    event_litpixel_threshold: float = 2.5
    event_inner_asics: bool = True
    save_hits_workers: int = 8
    slurm_partition: str = "upex"
    slurm_max_parallel: int = 20
    slurm_time: str = "01:00:00"
    slurm_memory: str = "4G"

    @property
    def fitting_dir(self) -> Path:
        """Directory for fitting products alongside reconstruction outputs."""
        return self.reconstruction_dir.parent / "fitting"

    @property
    def run_database_path(self) -> Path:
        """Typed run/sample metadata table used by runtime code."""
        return self.run_database_file or self.vds_dir / "run_sample_info.parquet"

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
                experiment.get(
                    "events_dir", Path(experiment["vds_dir"]).parent / "events"
                )
            ),
            metadata_dir=Path(experiment.get("metadata_dir", experiment["vds_dir"])),
            emc_dir=Path(
                experiment.get("emc_dir", Path(experiment["vds_dir"]).parent / "emc")
            ),
            reconstruction_dir=Path(
                experiment.get(
                    "reconstruction_dir",
                    Path(experiment["vds_dir"]).parent / "reconstruction",
                )
            ),
            reconstruction_detector_file=(
                Path(experiment["reconstruction_detector_file"])
                if experiment.get("reconstruction_detector_file")
                else None
            ),
            run_info_file=(
                Path(experiment["run_info_file"])
                if experiment.get("run_info_file")
                else None
            ),
            run_database_file=(
                Path(experiment["run_database_file"])
                if experiment.get("run_database_file")
                else None
            ),
            adu_per_photon=float(experiment.get("adu_per_photon", 1.0)),
            event_modules=tuple(experiment.get("event_modules", [3, 4, 8, 15])),
            event_litpixel_threshold=float(
                experiment.get("event_litpixel_threshold", 2.5)
            ),
            event_inner_asics=bool(experiment.get("event_inner_asics", True)),
            save_hits_workers=int(experiment.get("save_hits_workers", 8)),
            slurm_partition=slurm.get("partition", "upex"),
            slurm_max_parallel=slurm.get("max_parallel", 20),
            slurm_time=slurm.get("time", "01:00:00"),
            slurm_memory=slurm.get("memory", "4G"),
        )


def load_config(path: Path | str = DEFAULT_CONFIG) -> PipelineConfig:
    return PipelineConfig.from_toml(Path(path))
