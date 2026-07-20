"""Run a resumable multi-generation EMC/CLCC workflow through JobHelper.

Each reconstruction and likelihood stage is submitted to Slurm by ``jh``.
The coordinator records the resulting job IDs, waits for successful completion,
and only then creates the data-dependent manifest for the following stage.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import yaml

from spb_pipeline.config import DEFAULT_CONFIG, load_config
from spb_pipeline.reconstruction.clcc_workflow import (
    prepare_likelihood,
    prepare_next_iteration,
)


ACTIVE_STATES = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED"}
SUCCESS_STATES = {"COMPLETED"}
FAILURE_STATES = {
    "BOOT_FAIL",
    "CANCELLED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "TIMEOUT",
}


def _write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.stem + "_", suffix=".json", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _load_state(path: Path, label: str, generations: int) -> dict:
    if path.is_file():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("label") != label:
            raise ValueError(f"State label {state.get('label')!r} does not match {label!r}")
        return state
    return {
        "label": label,
        "generations": generations,
        "created": datetime.now(timezone.utc).isoformat(),
        "stages": {},
    }


def _matching_project(manifest: Path, project_log_dir: Path) -> Path | None:
    """Find the newest JobHelper record whose job configuration matches."""
    expected = yaml.safe_load(manifest.read_text(encoding="utf-8"))["jobs"]
    candidates = sorted(
        project_log_dir.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True
    )
    for path in candidates:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if record.get("config", {}).get("jobs") == expected and record.get("jobs"):
            return path
    return None


def _submit_with_jh(manifest: Path, project_dir: Path) -> Path:
    command = [
        "jh",
        "project",
        "from-config",
        str(manifest),
        "-",
        "run",
        "--nodry",
    ]
    print(f"Submitting with JobHelper: {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=project_dir, check=True)
    project_file = _matching_project(manifest, project_dir / "log" / "project")
    if project_file is None:
        raise RuntimeError(f"JobHelper submitted {manifest}, but its project record was not found")
    return project_file


def _register_stage(
    state: dict,
    state_path: Path,
    stage_name: str,
    manifest: Path,
    project_dir: Path,
) -> dict:
    saved = state["stages"].get(stage_name)
    if saved:
        return saved
    project_file = _matching_project(manifest, project_dir / "log" / "project")
    if project_file is None:
        project_file = _submit_with_jh(manifest, project_dir)
        adopted = False
    else:
        print(f"Adopting existing JobHelper project {project_file}", flush=True)
        adopted = True
    record = json.loads(project_file.read_text(encoding="utf-8"))
    saved = {
        "manifest": str(manifest.resolve()),
        "project_file": str(project_file.resolve()),
        "jobs": record["jobs"],
        "adopted": adopted,
        "submitted": record.get("time"),
    }
    state["stages"][stage_name] = saved
    _write_json_atomic(state_path, state)
    return saved


def _slurm_states(job_ids: list[int]) -> dict[int, tuple[str, str]]:
    result = subprocess.run(
        [
            "sacct",
            "-X",
            "-n",
            "-P",
            "-j",
            ",".join(map(str, job_ids)),
            "-o",
            "JobIDRaw,State,ExitCode",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    states: dict[int, tuple[str, str]] = {}
    requested = set(job_ids)
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if len(fields) < 3 or not fields[0].isdigit():
            continue
        job_id = int(fields[0])
        if job_id in requested:
            states[job_id] = (fields[1].split("+")[0], fields[2])
    return states


def _wait_for_stage(stage_name: str, stage: dict, poll_seconds: int) -> None:
    jobs = {name: int(job_id) for name, job_id in stage["jobs"].items()}
    while True:
        states = _slurm_states(list(jobs.values()))
        failures = {
            name: states[job_id]
            for name, job_id in jobs.items()
            if job_id in states and states[job_id][0] in FAILURE_STATES
        }
        if failures:
            details = ", ".join(
                f"{name}={jobs[name]}:{status}/{exit_code}"
                for name, (status, exit_code) in failures.items()
            )
            raise RuntimeError(f"Stage {stage_name} failed: {details}")
        completed = sum(
            states.get(job_id, ("", ""))[0] in SUCCESS_STATES for job_id in jobs.values()
        )
        active = sum(
            states.get(job_id, ("PENDING", ""))[0] in ACTIVE_STATES
            for job_id in jobs.values()
        )
        print(
            f"{stage_name}: {completed}/{len(jobs)} complete, {active} active/pending",
            flush=True,
        )
        if completed == len(jobs):
            return
        time.sleep(poll_seconds)


def run_sequence(
    config_path: Path,
    label: str,
    generations: int,
    datasets: int,
    patterns_per_dataset: int,
    models_per_job: int,
    reconstruction_iterations: int,
    sigma: float,
    seed: int,
    minimum_detector_radius: float,
    maximum_detector_radius: float,
    inplane_rotations: int,
    likelihood_beta: float,
    parquet_compression_level: int,
    poll_seconds: int,
    project_dir: Path,
    status_only: bool,
) -> None:
    if generations < 1:
        raise ValueError("generations must be at least 1")
    config = load_config(config_path)
    workdir = config.reconstruction_dir / "clcc_emc2d" / label
    initial_manifest = workdir / "iter0000" / "jobs.yaml"
    if not initial_manifest.is_file():
        raise FileNotFoundError(
            f"Prepare iteration 0 before running the sequence: {initial_manifest}"
        )
    state_path = workdir / "sequence_state.json"
    state = _load_state(state_path, label, generations)
    state["generations"] = generations
    _write_json_atomic(state_path, state)

    if status_only:
        if not state["stages"]:
            print(f"No submitted stages recorded in {state_path}")
            return
        for stage_name, stage in state["stages"].items():
            states = _slurm_states([int(value) for value in stage["jobs"].values()])
            counts: dict[str, int] = {}
            for job_id in stage["jobs"].values():
                name = states.get(int(job_id), ("UNKNOWN", ""))[0]
                counts[name] = counts.get(name, 0) + 1
            print(f"{stage_name}: {counts}")
        return

    for iteration in range(generations):
        iteration_dir = workdir / f"iter{iteration:04d}"
        reconstruction_manifest = iteration_dir / "jobs.yaml"
        if iteration > 0 and not reconstruction_manifest.is_file():
            prepare_next_iteration(
                config_path,
                label,
                iteration,
                datasets,
                patterns_per_dataset,
                models_per_job,
                reconstruction_iterations,
                sigma,
                seed + iteration * 1009,
                minimum_detector_radius,
                maximum_detector_radius,
            )
        reconstruction_name = f"iter{iteration:04d}/reconstruction"
        reconstruction = _register_stage(
            state, state_path, reconstruction_name, reconstruction_manifest, project_dir
        )
        _wait_for_stage(reconstruction_name, reconstruction, poll_seconds)

        likelihood_manifest = iteration_dir / "loglikeli_jobs.yaml"
        if not likelihood_manifest.is_file():
            prepare_likelihood(
                config_path,
                label,
                iteration,
                minimum_detector_radius,
                maximum_detector_radius,
                inplane_rotations,
                likelihood_beta,
                parquet_compression_level,
            )
        likelihood_name = f"iter{iteration:04d}/likelihood-clcc"
        likelihood = _register_stage(
            state, state_path, likelihood_name, likelihood_manifest, project_dir
        )
        _wait_for_stage(likelihood_name, likelihood, poll_seconds)
        clcc_path = iteration_dir / "loglikeli" / "cl.h5"
        assignments_path = iteration_dir / "max_loglikeli.parquet"
        if not clcc_path.is_file() or not assignments_path.is_file():
            raise RuntimeError(
                f"Stage {likelihood_name} completed without {clcc_path} and {assignments_path}"
            )

    state["completed"] = datetime.now(timezone.utc).isoformat()
    _write_json_atomic(state_path, state)
    print(f"Completed {generations} CLCC generations in {workdir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--datasets", type=int, default=128)
    parser.add_argument("--patterns-per-dataset", type=int, default=15000)
    parser.add_argument("--models-per-job", type=int, default=4)
    parser.add_argument("--reconstruction-iterations", type=int, default=80)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=333)
    parser.add_argument("--minimum-detector-radius", type=float, default=15.0)
    parser.add_argument("--maximum-detector-radius", type=float, default=250.0)
    parser.add_argument("--inplane-rotations", type=int, default=367)
    parser.add_argument("--likelihood-beta", type=float, default=1.0)
    parser.add_argument("--parquet-compression-level", type=int, default=9)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--status-only", action="store_true")
    args = parser.parse_args()
    run_sequence(
        args.config.resolve(),
        args.label,
        args.generations,
        args.datasets,
        args.patterns_per_dataset,
        args.models_per_job,
        args.reconstruction_iterations,
        args.sigma,
        args.seed,
        args.minimum_detector_radius,
        args.maximum_detector_radius,
        args.inplane_rotations,
        args.likelihood_beta,
        args.parquet_compression_level,
        args.poll_seconds,
        args.project_dir.resolve(),
        args.status_only,
    )


if __name__ == "__main__":
    main()
