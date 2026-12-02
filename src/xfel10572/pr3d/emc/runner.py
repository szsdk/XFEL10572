"""Fresh run records, checkpoints and resume verification for bounded pilots."""

import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

from . import Engine, contract, resume, save
from .checkpoint import digest_file

ROOT = Path("assets/results/pr_assisted_3d/rebuild-v1/emc")


def run(name, data, config, provenance):
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Pass a new run directory name")
    engine = Engine(data, config)
    binding = contract(engine, provenance, "uv.lock")
    path = ROOT / name
    path.mkdir(parents=True, exist_ok=False)
    initial = state = engine.initial()
    history = []
    hashes = {}
    parent = None
    with h5py.File(path/"measurement.h5", "x") as f:
        for key in ("frame_id", "pixel_id", "q", "exposure", "background"):
            f[key] = getattr(data, key)
        for key in ("indptr", "indices", "data"):
            f["counts/"+key] = getattr(data.counts, key)
        f["counts"].attrs["shape"] = data.counts.shape
    hashes["measurement.h5"] = digest_file(path/"measurement.h5")
    for i in range(len(config.beta)+1):
        if i:
            state, diag = engine.step(state)
            history.append(diag)
        name = f"step-{i:03}.h5"
        parent = hashes[name] = save(path/name, state, binding, parent)
    mid = len(config.beta)//2
    checkpoint = f"step-{mid:03}.h5"
    restarted = resume(path/checkpoint, engine, binding, sha256=hashes[checkpoint])
    for _ in config.beta[mid:]:
        restarted, _ = engine.step(restarted)
    for field in ("intensity", "coverage", "fluence", "direct_coverage"):
        np.testing.assert_array_equal(getattr(state, field), getattr(restarted, field))
    report = dict(binding=binding, git_revision=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(),
        command=sys.argv, frames=len(data.frame_id), pixels=len(data.pixel_id),
        photons=int(data.counts.sum()), supported_exposure=float(data.exposure.sum()),
        count_range=[int(engine.totals.min()), int(engine.totals.max())],
        direct_voxels=int(np.count_nonzero(state.direct_coverage)),
        final_mean_fluence=float(state.fluence.mean()),
        final_intensity_range=[float(state.intensity.min()), float(state.intensity.max())],
        history=history, restart_verified_from=mid, sha256=hashes)
    (path/"run.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return engine, initial, state, path
