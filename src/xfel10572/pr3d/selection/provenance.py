"""Publish checked stage products atomically and bind independent retries."""

from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from xfel10572.pr3d import inputs
from xfel10572.pr3d.inputs import sha256

HERE = Path(__file__).parent
LOCK = HERE.parents[3] / "uv.lock"
RECEIPT = "receipt.json"


def record(**values):
    return json.loads(json.dumps(values, sort_keys=True))


def binding(stage, release, config, stream, job, sources, upstream):
    return record(
        stage=stage, stream=stream, chunk=job, config=config,
        input_manifest=sha256(release.path / "manifest.json"),
        frozen_partition=release.manifest["artifacts"][f"discovery_{stream.lower()}.parquet"],
        lock=sha256(LOCK),
        source={
            path.name: sha256(path)
            for path in [HERE / "provenance.py", Path(inputs.__file__), *sources]
        },
        packages={
            name: importlib.metadata.version(name)
            for name in ("numpy", "polars", "scipy", "emcfile", "emcclassify", "neoemc",
                         "cupy-cuda12x", "scikit-learn")
        },
        upstream={str(path.name): sha256(path / RECEIPT) for path in upstream},
    )


def verify(path, expected=None):
    info = json.loads((path / RECEIPT).read_text())
    if expected is not None and info["binding"] != expected:
        raise ValueError(f"Stale stage binding at {path}")
    for name, digest in info["files"].items():
        if sha256(path / name) != digest:
            raise ValueError(f"Corrupt stage artifact at {path / name}")
    return info


@contextmanager
def publish(path, expected):
    if path.exists():
        verify(path, expected)
        print(f"Verified completed stage {path}", flush=True)
        yield None
        return
    work = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    try:
        yield work
        files = {str(f.relative_to(work)): sha256(f) for f in sorted(work.rglob("*")) if f.is_file()}
        if not files:
            raise ValueError(f"Empty stage {path}")
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip()
        (work / RECEIPT).write_text(json.dumps(record(
            binding=expected, files=files, revision=revision, python=sys.version,
            command=sys.argv, slurm_job=os.environ.get("SLURM_JOB_ID"),
            slurm_array=os.environ.get("SLURM_ARRAY_JOB_ID"),
            slurm_task=os.environ.get("SLURM_ARRAY_TASK_ID"),
        ), indent=2) + "\n")
        work.chmod(0o750)
        try:
            work.rename(path)
        except OSError:
            if not path.is_dir():
                raise
            verify(path, expected)
    finally:
        if work.exists():
            shutil.rmtree(work)
