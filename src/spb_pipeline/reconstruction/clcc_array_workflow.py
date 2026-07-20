"""Build one JobHelper graph for a complete multi-generation CLCC workflow.

Reconstruction and likelihood workers are represented by Slurm arrays. Short
preparation and CLCC aggregation jobs connect those arrays with ``afterok``
dependencies, allowing the complete graph to be submitted in one ``jh`` call.
"""

from __future__ import annotations

import argparse
import json
from itertools import count
from pathlib import Path
from typing import Any

import yaml

from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.reconstruction.clcc_emc2d import (
    EMC2DArgs,
    LocalEMCHitIndices,
    LogLikeliArgs,
    ModelRange,
    PatternSelection,
)
from spb_pipeline.reconstruction.clcc_workflow import (
    GPU_PREAMBLE,
    _detector_for_binning,
)


def _shell_script(command: str) -> str:
    return f"""
cd {Path.cwd()}
source /etc/profile.d/modules.sh
module load maxwell openmpi/5.0.3
export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-1}}
{command}
"""


def _cpu_preamble(dependencies: list[str], *, time: str = "01:00:00") -> dict:
    return {
        "output": "log/slurm/%j.out",
        "partition": "upex",
        "kill-on-invalid-dep": "yes",
        "ntasks": 1,
        "cpus-per-task": 4,
        "time": time,
        "mem": "32G",
        "dependency": {"afterok": dependencies},
    }


def _array_preamble(size: int, dependencies: list[str]) -> dict:
    if size < 1:
        raise ValueError("A job array must contain at least one task")
    preamble = dict(GPU_PREAMBLE)
    preamble["output"] = "log/slurm/%A_%a.out"
    preamble["array"] = f"0-{size - 1}"
    preamble["dependency"] = {"afterok": dependencies}
    return preamble


def _gpu_preamble(dependencies: list[str], *, time: str = "02:00:00") -> dict:
    """Return a non-array GPU preamble for CuPy aggregation stages."""
    preamble = dict(GPU_PREAMBLE)
    preamble["output"] = "log/slurm/%j.out"
    preamble["time"] = time
    preamble["dependency"] = {"afterok": dependencies}
    return preamble


def _nested_job(command: str, args: Any) -> dict:
    return {
        "command": command,
        "config": json.loads(args.model_dump_json()),
    }


def _array_job(tasks: list[dict], dependencies: list[str]) -> dict:
    return {
        "command": "job_array",
        "config": {"jobs": tasks},
        "job_preamble": _array_preamble(len(tasks), dependencies),
    }


def _reconstruction_tasks(
    detector_file: Path,
    emc_dir: Path,
    pattern_paths: list[Path],
    model_dir: Path,
    models_per_task: int,
    reconstruction_iterations: int,
    seed: int,
    minimum_detector_radius: float,
    maximum_detector_radius: float,
    binning: int,
) -> list[dict]:
    model_ids = count()
    tasks = []
    for task_index, pattern_path in enumerate(pattern_paths):
        models = [next(model_ids) for _ in range(models_per_task)]
        args = EMC2DArgs(
            detector_fn=str(detector_file),
            pattern_fn=LocalEMCHitIndices(
                emc_dir=str(emc_dir if binning == 1 else emc_dir / "bin4"),
                bin=binning,
                patterns=PatternSelection(frame_ids_fn=str(pattern_path.resolve())),
            ),
            output_fn=str(model_dir / f"{min(models):05d}_{max(models):05d}.parquet"),
            num_iterations=reconstruction_iterations,
            models=models,
            num_single=0,
            seed=seed + task_index * 23,
            minimum_detector_radius=minimum_detector_radius,
            maximum_detector_radius=maximum_detector_radius,
        )
        tasks.append(
            _nested_job(
                "spb_pipeline.reconstruction.clcc_emc2d.EMC2DArgs",
                args,
            )
        )
    return tasks


def _likelihood_tasks(
    detector_file: Path,
    emc_dir: Path,
    frame_chunks: list[Path],
    iteration_dir: Path,
    expected_models: int,
    minimum_detector_radius: float,
    maximum_detector_radius: float,
    inplane_rotations: int,
    beta: float,
    parquet_compression_level: int,
    binning: int,
) -> list[dict]:
    validated_model_dir = iteration_dir / "models_validated"
    output_dir = iteration_dir / "loglikeli"
    model_range = ModelRange(start=0, end=expected_models)
    tasks = []
    for chunk in frame_chunks:
        args = LogLikeliArgs(
            detector_fn=str(detector_file),
            pattern_fn=LocalEMCHitIndices(
                emc_dir=str(emc_dir if binning == 1 else emc_dir / "bin4"),
                bin=binning,
                patterns=PatternSelection(frame_ids_fn=str(chunk.resolve())),
            ),
            output_fn=str(
                output_dir
                / f"{chunk.stem}_{model_range.start:05d}_{model_range.end:05d}.parquet"
            ),
            model_files_glob=str(validated_model_dir / "*.parquet"),
            models=model_range,
            minimum_detector_radius=minimum_detector_radius,
            maximum_detector_radius=maximum_detector_radius,
            inplane_rotations=inplane_rotations,
            beta=beta,
            parquet_compression_level=parquet_compression_level,
        )
        tasks.append(
            _nested_job(
                "spb_pipeline.reconstruction.clcc_emc2d.LogLikeliArgs",
                args,
            )
        )
    return tasks


def build_dependency_graph(
    config_path: Path,
    label: str,
    generations: int = 3,
    datasets: int = 128,
    patterns_per_dataset: int = 15000,
    models_per_task: int = 4,
    reconstruction_iterations: int = 80,
    sigma: float = 0.5,
    seed: int = 333,
    minimum_detector_radius: float = 0.0,
    maximum_detector_radius: float = 350.0,
    inplane_rotations: int = 367,
    likelihood_beta: float = 1.0,
    parquet_compression_level: int = 9,
    output: Path | None = None,
    binning: int = 4,
) -> Path:
    """Write a complete array/dependency manifest without submitting it."""
    if generations < 1:
        raise ValueError("generations must be at least 1")
    if datasets < 1 or models_per_task < 1:
        raise ValueError("datasets and models_per_task must be at least 1")
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    detector_file = _detector_for_binning(config, binning)
    workdir = config.reconstruction_dir / "clcc_emc2d" / label
    initial_manifest = workdir / "iter0000" / "jobs.yaml"
    if not initial_manifest.is_file():
        raise FileNotFoundError(
            f"Prepare iteration 0 before building the graph: {initial_manifest}"
        )
    frame_chunks = sorted((workdir / "chunks").glob("chunk_*.parquet"))
    if not frame_chunks:
        raise FileNotFoundError(f"No frame chunks in {workdir / 'chunks'}")

    initial = yaml.safe_load(initial_manifest.read_text(encoding="utf-8"))["jobs"]
    initial_tasks = [
        {"command": job["command"], "config": job["config"]} for job in initial.values()
    ]
    if not initial_tasks:
        raise ValueError(f"No reconstruction tasks in {initial_manifest}")
    initial_cutoffs = {
        (
            task["config"].get("minimum_detector_radius", 15.0),
            task["config"].get("maximum_detector_radius", 250.0),
        )
        for task in initial_tasks
    }
    requested_cutoffs = (minimum_detector_radius, maximum_detector_radius)
    if initial_cutoffs != {requested_cutoffs}:
        raise ValueError(
            f"Iteration-0 reconstruction uses radial cutoffs {initial_cutoffs}, "
            f"but the dependency graph requested {requested_cutoffs}"
        )
    initial_binnings = {
        task["config"].get("pattern_fn", {}).get("bin", 4) for task in initial_tasks
    }
    if initial_binnings != {binning}:
        raise ValueError(
            f"Iteration-0 reconstruction uses binning {initial_binnings}, "
            f"but the dependency graph requested bin{binning}"
        )

    jobs: dict[str, dict] = {}
    for iteration in range(generations):
        prefix = f"iter{iteration:04d}"
        iteration_dir = workdir / prefix
        reconstruction_name = f"{prefix}_reconstruction"
        if iteration == 0:
            reconstruction_tasks = initial_tasks
            reconstruction_dependencies = ["START"]
            expected_models = sum(
                len(task["config"]["models"]) for task in initial_tasks
            )
        else:
            prepare_name = f"{prefix}_prepare_patterns"
            previous_clcc = f"iter{iteration - 1:04d}_clcc"
            prepare_command = (
                f"uv run spb-clcc-next {label} --config {config_path} "
                f"--iteration {iteration} --datasets {datasets} "
                f"--patterns-per-dataset {patterns_per_dataset} "
                f"--models-per-job {models_per_task} "
                f"--reconstruction-iterations {reconstruction_iterations} "
                f"--sigma {sigma} --seed {seed + iteration * 1009} "
                f"--minimum-detector-radius {minimum_detector_radius} "
                f"--maximum-detector-radius {maximum_detector_radius}"
                f" --bin {binning}"
            )
            jobs[prepare_name] = {
                "command": "shell",
                "config": {"sh": _shell_script(prepare_command)},
                "job_preamble": _cpu_preamble([previous_clcc]),
            }
            pattern_paths = [
                iteration_dir / "patterns" / f"{index:04d}.parquet"
                for index in range(datasets)
            ]
            reconstruction_tasks = _reconstruction_tasks(
                detector_file,
                config.emc_dir,
                pattern_paths,
                iteration_dir / "models",
                models_per_task,
                reconstruction_iterations,
                seed + iteration * 1009,
                minimum_detector_radius,
                maximum_detector_radius,
                binning,
            )
            reconstruction_dependencies = [prepare_name]
            expected_models = datasets * models_per_task

        jobs[reconstruction_name] = _array_job(
            reconstruction_tasks, reconstruction_dependencies
        )

        validate_name = f"{prefix}_validate_models"
        validate_command = (
            f"uv run spb-clcc-likelihood {label} --config {config_path} "
            f"--iteration {iteration} "
            f"--minimum-detector-radius {minimum_detector_radius} "
            f"--maximum-detector-radius {maximum_detector_radius} "
            f"--inplane-rotations {inplane_rotations} "
            f"--beta {likelihood_beta} "
            f"--parquet-compression-level {parquet_compression_level}"
            f" --bin {binning}"
        )
        jobs[validate_name] = {
            "command": "shell",
            "config": {"sh": _shell_script(validate_command)},
            "job_preamble": _cpu_preamble([reconstruction_name]),
        }

        likelihood_name = f"{prefix}_likelihood"
        likelihood_tasks = _likelihood_tasks(
            detector_file,
            config.emc_dir,
            frame_chunks,
            iteration_dir,
            expected_models,
            minimum_detector_radius,
            maximum_detector_radius,
            inplane_rotations,
            likelihood_beta,
            parquet_compression_level,
            binning,
        )
        jobs[likelihood_name] = _array_job(likelihood_tasks, [validate_name])

        clcc_name = f"{prefix}_clcc"
        clcc_command = (
            "uv run python -m fire "
            "spb_pipeline.reconstruction.clcc_emc2d.clcc main "
            f"{iteration_dir / 'loglikeli'} {iteration_dir / 'models_validated'}"
        )
        jobs[clcc_name] = {
            "command": "shell",
            "config": {"sh": _shell_script(clcc_command)},
            "job_preamble": _gpu_preamble([likelihood_name], time="04:00:00"),
        }

    output = output or workdir / "dependency_jobs.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump({"jobs": jobs}, sort_keys=False), encoding="utf-8")
    print(
        f"Wrote {len(jobs)} dependent Slurm jobs, including "
        f"{generations * 2} arrays, to {output}"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--datasets", type=int, default=128)
    parser.add_argument("--patterns-per-dataset", type=int, default=15000)
    parser.add_argument("--models-per-task", type=int, default=4)
    parser.add_argument("--reconstruction-iterations", type=int, default=80)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=333)
    parser.add_argument("--minimum-detector-radius", type=float, default=0.0)
    parser.add_argument("--maximum-detector-radius", type=float, default=350.0)
    parser.add_argument("--inplane-rotations", type=int, default=367)
    parser.add_argument("--likelihood-beta", type=float, default=1.0)
    parser.add_argument("--parquet-compression-level", type=int, default=9)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bin", dest="binning", type=int, choices=(1, 4), default=4)
    args = parser.parse_args()
    build_dependency_graph(
        args.config,
        args.label,
        args.generations,
        args.datasets,
        args.patterns_per_dataset,
        args.models_per_task,
        args.reconstruction_iterations,
        args.sigma,
        args.seed,
        args.minimum_detector_radius,
        args.maximum_detector_radius,
        args.inplane_rotations,
        args.likelihood_beta,
        args.parquet_compression_level,
        args.output,
        args.binning,
    )


if __name__ == "__main__":
    main()
