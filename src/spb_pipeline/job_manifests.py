"""Shared construction and safe writing of JobHelper YAML manifests."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import yaml

from spb_pipeline.config import PipelineConfig


def array_spec(task_count: int, max_parallel: int) -> str:
    """Return a Slurm array expression, optionally capped with ``%N``."""
    if task_count < 1:
        raise ValueError("A job array needs at least one task")
    base = f"0-{task_count - 1}"
    return f"{base}%{max_parallel}" if max_parallel > 0 else base


def job_array(
    job_names: list[str],
    config: PipelineConfig,
    *,
    cpus: int = 1,
    dependency: str = "START",
    max_parallel: int | None = None,
    partition: str | None = None,
) -> dict[str, object]:
    """Build the common JobHelper array wrapper used by CPU pipeline stages."""
    return {
        "command": "job_helper.JobArrayArg",
        "config": {"jobs": job_names},
        "job_preamble": {
            "array": array_spec(
                len(job_names),
                config.slurm_max_parallel if max_parallel is None else max_parallel,
            ),
            "cpus-per-task": cpus,
            "dependency": [dependency],
            "kill-on-invalid-dep": "yes",
            "mem": config.slurm_memory,
            "ntasks": 1,
            "partition": partition or config.slurm_partition,
            "time": config.slurm_time,
        },
    }


def write_manifest(
    path: Path, manifest: dict[str, object], *, keep_previous: bool = True
) -> bool:
    """Atomically write YAML, retaining changed prior content when requested.

    Returns ``True`` when a file was written and ``False`` when the existing
    file already represented the same YAML value.
    """
    path = Path(path)
    rendered = yaml.safe_dump(manifest, sort_keys=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        current = path.read_text(encoding="utf-8")
        if yaml.safe_load(current) == manifest:
            print(f"Unchanged: {path}")
            return False
        if keep_previous:
            backup = path.with_suffix(path.suffix + ".previous")
            backup.write_text(current, encoding="utf-8")
            print(f"Saved previous manifest to {backup}")

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.stem + "_", suffix=path.suffix, dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(rendered)
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)
    print(f"Wrote {path}")
    return True
