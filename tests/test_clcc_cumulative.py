from types import SimpleNamespace

import numpy as np
import polars as pl
import yaml

from spb_pipeline.clcc_emc2d_cumulative import array_workflow
from spb_pipeline.clcc_emc2d_cumulative.clcc import (
    _previous_assignment,
    _registry_paths_through,
    build_cumulative_assignment,
)
from spb_pipeline.clcc_emc2d_cumulative.workflow import validate_and_register


def _model(value: float) -> np.ndarray:
    model = np.full((5, 5), value, dtype=np.float32)
    return model


def test_validation_preserves_global_ids_and_generation(tmp_path, monkeypatch):
    reconstruction_dir = tmp_path / "reconstruction"
    workdir = reconstruction_dir / "clcc_emc2d_cumulative" / "test"
    model_dir = workdir / "iter0001" / "models"
    model_dir.mkdir(parents=True)
    pl.DataFrame(
        {"model_id": [7, 8], "model": np.stack([_model(1), _model(2)])}
    ).write_parquet(model_dir / "models.parquet")
    monkeypatch.setattr(
        "spb_pipeline.clcc_emc2d_cumulative.workflow.load_config",
        lambda _: SimpleNamespace(reconstruction_dir=reconstruction_dir),
    )

    path = validate_and_register(tmp_path / "config.toml", "test", 1)
    result = pl.read_parquet(path)

    assert result["model_id"].to_list() == [7, 8]
    assert result["source_model_id"].to_list() == [7, 8]
    assert result["generation"].to_list() == [1, 1]
    assert (workdir / "iter0001" / "loglikeli").is_dir()


def test_previous_assignment_is_required_after_generation_zero(tmp_path):
    workdir = tmp_path / "test"
    (workdir / "iter0000").mkdir(parents=True)
    (workdir / "iter0000" / "max_loglikeli.parquet").touch()

    assert _previous_assignment(workdir / "iter0000") is None
    assert _previous_assignment(workdir / "iter0001") == (
        workdir / "iter0000" / "max_loglikeli.parquet"
    )


def test_registry_read_is_limited_to_current_generation(tmp_path):
    for iteration in range(4):
        (tmp_path / f"iter{iteration:04d}.parquet").touch()

    assert [path.name for path in _registry_paths_through(tmp_path, 2)] == [
        "iter0000.parquet",
        "iter0001.parquet",
        "iter0002.parquet",
    ]


def test_cumulative_assignment_retains_exact_historical_runner_up(tmp_path):
    previous = tmp_path / "previous.parquet"
    current = tmp_path / "current.parquet"
    pl.DataFrame(
        {
            "hit_id": [1, 2],
            "model_id": [10, 10],
            "loglikeli": [100.0, 100.0],
            "second_model_id": [9, 9],
            "second_loglikeli": [90.0, 90.0],
            "model_loglikeli_gap": [10.0, 10.0],
            "models_evaluated": [5, 5],
        }
    ).write_parquet(previous)
    pl.DataFrame(
        {
            "hit_id": [1, 2],
            "model_id": [20, 20],
            "loglikeli": [80.0, 110.0],
        }
    ).write_parquet(current)

    result = build_cumulative_assignment([current], previous).sort("hit_id")

    assert result["model_id"].to_list() == [10, 20]
    assert result["second_model_id"].to_list() == [9, 10]
    assert result["second_loglikeli"].to_list() == [90.0, 100.0]
    assert result["models_evaluated"].to_list() == [6, 6]
    assert result["model_loglikeli_gap"].to_list() == [10.0, 10.0]


def test_graph_allocates_global_model_ranges_and_cumulative_paths(
    tmp_path, monkeypatch
):
    reconstruction_dir = tmp_path / "reconstruction"
    workdir = reconstruction_dir / "clcc_emc2d_cumulative" / "test"
    (workdir / "iter0000").mkdir(parents=True)
    (workdir / "chunks").mkdir()
    (workdir / "chunks" / "chunk_000.parquet").touch()
    initial_jobs = {
        f"emc2d_{index}": {
            "command": "spb_pipeline.clcc_emc2d_cumulative.EMC2DArgs",
            "config": {
                "models": [index * 2, index * 2 + 1],
                "minimum_detector_radius": 0.0,
                "maximum_detector_radius": 350.0,
                "pattern_fn": {"bin": 4},
            },
        }
        for index in range(2)
    }
    (workdir / "iter0000" / "jobs.yaml").write_text(
        yaml.safe_dump({"jobs": initial_jobs}), encoding="utf-8"
    )
    detector = tmp_path / "detector.h5"
    detector.touch()
    monkeypatch.setattr(
        array_workflow,
        "load_config",
        lambda _: SimpleNamespace(
            reconstruction_dir=reconstruction_dir,
            detector_file=tmp_path / "detector-bin1.h5",
            reconstruction_detector_file=detector,
            emc_dir=tmp_path / "emc",
        ),
    )

    output = array_workflow.build_dependency_graph(
        tmp_path / "config.toml",
        "test",
        generations=3,
        datasets=3,
        models_per_task=2,
    )
    jobs = yaml.safe_load(output.read_text(encoding="utf-8"))["jobs"]

    generation_one = jobs["iter0001_reconstruction"]["config"]["jobs"]
    generation_two = jobs["iter0002_reconstruction"]["config"]["jobs"]
    assert generation_one[0]["config"]["models"] == [4, 5]
    assert generation_one[-1]["config"]["models"] == [8, 9]
    assert generation_two[0]["config"]["models"] == [10, 11]
    likelihood = jobs["iter0002_likelihood"]["config"]["jobs"][0]["config"]
    assert likelihood["models"] == {"start": 10, "end": 16}
    assert likelihood["model_files_glob"].endswith(
        "model_registry/iter0002.parquet"
    )
    clcc_script = jobs["iter0002_clcc"]["config"]["sh"]
    assert "clcc_emc2d_cumulative.clcc" in clcc_script
    assert "model_registry" in clcc_script
