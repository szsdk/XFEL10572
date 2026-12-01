"""Submit or continue a journaled Slurm graph from an immutable code snapshot."""

import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile

from prepare import ROOT
from xfel10572.emc_source import SAMPLES


def submit():
    root = ROOT.resolve()
    gate = json.loads((root / "pilot/iter0000/summary.json").read_text())
    if gate["hits"] != 1024 or gate["occupied"] < 2:
        raise ValueError(f"Pilot did not pass: {gate}")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    snapshot = root / "code" / sha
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
        (snapshot / ".venv").symlink_to(Path(".venv").resolve())
    env = dict(os.environ, XFEL_EXPANDED_ROOT=str(root))
    env.pop("TMPDIR", None)
    ledger = root / "jobs.jsonl"
    jobs = {}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            item = json.loads(line)
            jobs[item["sample"], item["gen"], item["stage"]] = item["job"]
            if item["commit"] != sha:
                raise ValueError("Continue with the recorded submission commit")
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
                    f"--chdir={snapshot}",
                    f"--job-name=c137-{sample}-g{gen}-{stage}",
                    f"--output={root}/%x-%A_%a.log",
                    "--kill-on-invalid-dep=yes",
                ]
                if dependency:
                    cmd += [f"--dependency=afterok:{dependency}"]
                if lanes > 1:
                    cmd += [f"--array=0-{lanes - 1}%2"]
                cmd += [
                    str(snapshot / "runtime/tsne_2d_emc/expanded/job.sh"),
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
                record = dict(
                    sample=sample,
                    gen=gen,
                    stage=stage,
                    job=job,
                    depends_on=dependency,
                    commit=sha,
                    command=shlex.join(cmd),
                )
                with ledger.open("a") as out:
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    os.fsync(out.fileno())
                dependency = job
                print(sample, gen, stage, job, flush=True)


if __name__ == "__main__":
    submit()
