"""Paths and batch resources for run and frame metadata production."""

from dataclasses import dataclass
from pathlib import Path
import tomllib

DEFAULT_CONFIG = Path("runtime/vds_metadata/p010572.toml")


@dataclass(frozen=True)
class PipelineConfig:
    vds_dir: Path
    events_dir: Path
    metadata_dir: Path
    run_info_file: Path | None
    run_database_path: Path
    slurm_partition: str
    slurm_max_parallel: int
    slurm_time: str
    slurm_memory: str


def load_config(path: Path | str = DEFAULT_CONFIG) -> PipelineConfig:
    path = Path(path).resolve()
    with path.open("rb") as stream:
        values = tomllib.load(stream)
    experiment = values["experiment"]
    slurm = values.get("slurm", {})
    vds = path.parent / experiment["vds_dir"]
    output = path.parent / experiment.get("metadata_dir", vds)
    source = experiment.get("run_info_file")
    return PipelineConfig(
        vds_dir=vds,
        events_dir=path.parent / experiment.get("events_dir", vds.parent / "events"),
        metadata_dir=output,
        run_info_file=path.parent / source if source else None,
        run_database_path=path.parent / experiment.get(
            "run_database_file", vds / "run_sample_info.parquet"
        ),
        slurm_partition=slurm.get("partition", "upex"),
        slurm_max_parallel=int(slurm.get("max_parallel", 20)),
        slurm_time=slurm.get("time", "01:00:00"),
        slurm_memory=slurm.get("memory", "4G"),
    )
