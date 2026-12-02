"""Submit or continue a journaled Slurm graph from an immutable code snapshot."""

import fcntl
import io
import json
import os
import shlex
import subprocess
import tarfile
from pathlib import Path

from study import JOB_PREFIX, ROOT, STUDY

from xfel10572.emc_source import SAMPLES


def freeze(sha):
    snapshot = ROOT / "code" / sha
    if not snapshot.exists():
        archive = subprocess.check_output(
            [
                "git",
                "archive",
                sha,
                "src",
                "runtime/tsne_2d_emc",
                "pyproject.toml",
                "uv.lock",
            ]
        )
        snapshot.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(snapshot, filter="data")
        (snapshot / "assets").symlink_to(Path("assets").resolve())
        (snapshot / ".venv").symlink_to(Path(".venv").resolve())
        for path in snapshot.rglob("*"):
            if not path.is_symlink():
                path.chmod(path.stat().st_mode & ~0o222)
        snapshot.chmod(snapshot.stat().st_mode & ~0o222)
    return snapshot


def submit():
    root = ROOT.resolve()
    for name in SAMPLES:
        gate = json.loads((root / name / "pilot/iter0000/summary.json").read_text())
        if gate["hits"] != 1024 or gate["occupied"] < 2:
            raise ValueError(f"{name} pilot failed: {gate}")
    ledger = root / "jobs.jsonl"
    entries = (
        [json.loads(line) for line in ledger.read_text().splitlines()]
        if ledger.exists()
        else []
    )
    if entries:
        sha = entries[0]["commit"]
    elif Path.cwd().parent == root / "code":
        sha = Path.cwd().name
    else:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    snapshot = freeze(sha)
    env = dict(os.environ)
    env.pop("TMPDIR", None)
    jobs = {
        (item["sample"], item["gen"], item["stage"]): item["job"] for item in entries
    }
    for sample in SAMPLES:
        dependency = None
        for gen in range(5):
            stages = ["fit", "register", "score", "embed"]
            if gen:
                stages.insert(0, "next")
            for stage in stages:
                key = (sample, gen, stage)
                if key in jobs:
                    dependency = jobs[key]
                    continue
                lanes = 8 if stage in ("fit", "score") else 1
                cmd = [
                    "sbatch",
                    "--parsable",
                    f"--export=ALL,XFEL10572_STUDY={STUDY}",
                    f"--chdir={snapshot}",
                    f"--job-name={JOB_PREFIX}-{sample}-g{gen}-{stage}",
                    f"--output={root}/%x-%A_%a.log",
                    "--kill-on-invalid-dep=yes",
                ]
                if dependency:
                    cmd += [f"--dependency=afterok:{dependency}"]
                if lanes > 1:
                    cmd += [f"--array=0-{lanes - 1}%2"]
                cmd += [
                    str(snapshot / "runtime/tsne_2d_emc/cleanup_v2/job.sh"),
                    sample,
                    stage,
                    str(gen),
                    str(lanes),
                ]
                job = (
                    subprocess.check_output(cmd, env=env, text=True)
                    .strip()
                    .split(";")[0]
                )
                assert job.isdigit()
                record = {
                    "sample": sample,
                    "gen": gen,
                    "stage": stage,
                    "job": job,
                    "depends_on": dependency,
                    "commit": sha,
                    "command": shlex.join(cmd),
                }
                with ledger.open("a") as out:
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    os.fsync(out.fileno())
                dependency = job
                print(sample, gen, stage, job, flush=True)


if __name__ == "__main__":
    with (ROOT / "submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        submit()
