from types import SimpleNamespace

import yaml

from spb_pipeline.reconstruction import clcc_array_workflow as workflow


def test_dependency_graph_uses_arrays_and_afterok_dependencies(tmp_path, monkeypatch):
    reconstruction_dir = tmp_path / "reconstruction"
    workdir = reconstruction_dir / "clcc_emc2d" / "test"
    (workdir / "iter0000").mkdir(parents=True)
    (workdir / "chunks").mkdir()
    (workdir / "chunks" / "chunk_000.parquet").touch()
    initial_jobs = {
        f"emc2d_{index}": {
            "command": "spb_pipeline.reconstruction.clcc_emc2d.EMC2DArgs",
            "config": {
                "models": [index * 2, index * 2 + 1],
                "minimum_detector_radius": 0.0,
                "maximum_detector_radius": 350.0,
            },
            "job_preamble": {"dependency": ["START"]},
        }
        for index in range(2)
    }
    (workdir / "iter0000" / "jobs.yaml").write_text(
        yaml.safe_dump({"jobs": initial_jobs}), encoding="utf-8"
    )
    monkeypatch.setattr(
        workflow,
        "load_config",
        lambda _: SimpleNamespace(
            reconstruction_dir=reconstruction_dir,
            detector_file=tmp_path / "detector-bin1.h5",
            reconstruction_detector_file=tmp_path / "detector.h5",
            emc_dir=tmp_path / "emc",
        ),
    )
    (tmp_path / "detector.h5").touch()

    output = workflow.build_dependency_graph(
        tmp_path / "config.toml",
        "test",
        generations=3,
        datasets=3,
        models_per_task=2,
    )
    jobs = yaml.safe_load(output.read_text(encoding="utf-8"))["jobs"]

    assert len(jobs) == 14
    assert jobs["iter0000_reconstruction"]["command"] == "job_array"
    assert jobs["iter0000_reconstruction"]["job_preamble"]["array"] == "0-1"
    assert jobs["iter0001_reconstruction"]["job_preamble"]["array"] == "0-2"
    assert jobs["iter0002_likelihood"]["job_preamble"]["array"] == "0-0"
    assert jobs["iter0001_prepare_patterns"]["job_preamble"]["dependency"] == {
        "afterok": ["iter0000_clcc"]
    }
    assert jobs["iter0001_reconstruction"]["job_preamble"]["dependency"] == {
        "afterok": ["iter0001_prepare_patterns"]
    }
    assert jobs["iter0001_validate_models"]["job_preamble"]["dependency"] == {
        "afterok": ["iter0001_reconstruction"]
    }
    assert jobs["iter0001_likelihood"]["job_preamble"]["dependency"] == {
        "afterok": ["iter0001_validate_models"]
    }
    assert jobs["iter0001_clcc"]["job_preamble"]["dependency"] == {
        "afterok": ["iter0001_likelihood"]
    }
    assert jobs["iter0001_clcc"]["job_preamble"]["partition"] == "upex,allgpu"
    assert jobs["iter0001_clcc"]["job_preamble"]["constraint"] == ("GPU,A100|V100|P100")


def test_array_preamble_rejects_an_empty_array():
    try:
        workflow._array_preamble(0, ["START"])
    except ValueError as error:
        assert "at least one" in str(error)
    else:
        raise AssertionError("An empty Slurm array must be rejected")


def test_dependency_graph_propagates_bin1(tmp_path, monkeypatch):
    reconstruction_dir = tmp_path / "reconstruction"
    workdir = reconstruction_dir / "clcc_emc2d" / "bin1"
    (workdir / "iter0000").mkdir(parents=True)
    (workdir / "chunks").mkdir()
    (workdir / "chunks" / "chunk_000.parquet").touch()
    initial = {
        "command": "spb_pipeline.reconstruction.clcc_emc2d.EMC2DArgs",
        "config": {
            "models": [0],
            "minimum_detector_radius": 10.0,
            "maximum_detector_radius": 350.0,
            "pattern_fn": {"bin": 1},
        },
    }
    (workdir / "iter0000" / "jobs.yaml").write_text(
        yaml.safe_dump({"jobs": {"emc2d_000": initial}}), encoding="utf-8"
    )
    detector = tmp_path / "detector-bin1.h5"
    detector.touch()
    monkeypatch.setattr(
        workflow,
        "load_config",
        lambda _: SimpleNamespace(
            reconstruction_dir=reconstruction_dir,
            detector_file=detector,
            reconstruction_detector_file=tmp_path / "detector-bin4.h5",
            emc_dir=tmp_path / "emc",
        ),
    )

    output = workflow.build_dependency_graph(
        tmp_path / "config.toml",
        "bin1",
        generations=1,
        minimum_detector_radius=10.0,
        maximum_detector_radius=350.0,
        binning=1,
    )
    jobs = yaml.safe_load(output.read_text(encoding="utf-8"))["jobs"]
    task = jobs["iter0000_likelihood"]["config"]["jobs"][0]["config"]
    assert task["detector_fn"] == str(detector)
    assert task["pattern_fn"]["bin"] == 1
