from pathlib import Path

import yaml

from spb_pipeline.config import PipelineConfig
from spb_pipeline.job_manifests import array_spec, job_array, write_manifest


def _config(tmp_path: Path) -> PipelineConfig:
    return PipelineConfig(
        proposal_dir=tmp_path / "proposal",
        vds_dir=tmp_path / "vds",
        detector_file=tmp_path / "detector.h5",
        events_dir=tmp_path / "events",
        metadata_dir=tmp_path / "metadata",
        emc_dir=tmp_path / "emc",
        reconstruction_dir=tmp_path / "reconstruction",
        slurm_partition="upex",
        slurm_max_parallel=3,
        slurm_time="02:00:00",
        slurm_memory="8G",
    )


def test_array_spec_with_and_without_limit():
    assert array_spec(5, 3) == "0-4%3"
    assert array_spec(5, 0) == "0-4"


def test_job_array_uses_scheduler_config(tmp_path: Path):
    result = job_array(["one", "two"], _config(tmp_path), cpus=8)
    assert result["config"] == {"jobs": ["one", "two"]}
    assert result["job_preamble"] == {
        "array": "0-1%3",
        "cpus-per-task": 8,
        "dependency": ["START"],
        "kill-on-invalid-dep": "yes",
        "mem": "8G",
        "ntasks": 1,
        "partition": "upex",
        "time": "02:00:00",
    }


def test_manifest_write_is_atomic_idempotent_and_backed_up(tmp_path: Path):
    path = tmp_path / "jobs" / "manifest.yaml"
    first = {"jobs": {"one": {"command": "first"}}}
    second = {"jobs": {"two": {"command": "second"}}}
    assert write_manifest(path, first)
    assert not write_manifest(path, first)
    assert write_manifest(path, second)
    assert yaml.safe_load(path.read_text()) == second
    backup = path.with_suffix(".yaml.previous")
    assert yaml.safe_load(backup.read_text()) == first
    assert not list(path.parent.glob("manifest_*.yaml"))
