"""Immutable, content-checked checkpoints bound to ordered data and implementation."""

from dataclasses import asdict, fields
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import tempfile

import h5py
import numpy as np

from .model import State


SCHEMA = "xfel10572.pr3d.rebuild-v1.emc/1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest_file(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest_array(array):
    h = hashlib.sha256(canonical([array.dtype.str, array.shape]).encode())
    h.update(np.ascontiguousarray(array).view(np.uint8))
    return h.hexdigest()


def contract(engine, provenance, lockfile):
    d = engine.data
    names = ("frame_id", "pixel_id", "q", "exposure", "background")
    arrays = {key: digest_array(getattr(d, key)) for key in names}
    for key in ("indptr", "indices", "data"):
        arrays["counts." + key] = digest_array(getattr(d.counts, key))
    directory = Path(__file__).parent
    return dict(schema=SCHEMA, provenance=provenance, arrays=arrays,
                config=asdict(engine.config), lock_sha256=digest_file(lockfile),
                implementation={p.name: digest_file(p) for p in sorted(directory.glob("*.py"))},
                python=platform.python_version(),
                packages={name: version(name) for name in ("numpy", "scipy", "h5py", "emcfile", "polars")})


def _state_digest(state):
    return {f.name: digest_array(getattr(state, f.name)) for f in fields(state)
            if f.name != "iteration"}


def save(path, state, binding, parent=None):
    """Atomically publish a new checkpoint. parent is the previous file's SHA-256."""
    path = Path(path)
    meta = canonical(dict(binding=binding, iteration=state.iteration,
                          parent_sha256=parent, arrays=_state_digest(state)))
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with h5py.File(tmp_path, "w") as handle:
            handle.attrs["metadata"] = meta
            handle.attrs["metadata_sha256"] = hashlib.sha256(meta.encode()).hexdigest()
            for f in fields(state):
                if f.name != "iteration":
                    handle.create_dataset(f.name, data=getattr(state, f.name))
        os.link(tmp_path, path)
    finally:
        tmp_path.unlink()
    return digest_file(path)


def resume(path, engine, expected, *, sha256):
    """Require a hash from the run record and recompute the expected input binding."""
    if expected["schema"] != SCHEMA or digest_file(path) != sha256:
        raise ValueError("Checkpoint schema or artifact fingerprint mismatch")
    with h5py.File(path, "r") as handle:
        raw = handle.attrs["metadata"]
        if hashlib.sha256(raw.encode()).hexdigest() != handle.attrs["metadata_sha256"]:
            raise ValueError("Checkpoint metadata mismatch")
        meta = json.loads(raw)
        if canonical(meta["binding"]) != canonical(expected):
            raise ValueError("Checkpoint input, configuration or implementation mismatch")
        state = State(**{f.name: meta["iteration"] if f.name == "iteration" else handle[f.name][:]
                         for f in fields(State)})
    if _state_digest(state) != meta["arrays"]:
        raise ValueError("Checkpoint array fingerprint mismatch")
    engine.check(state)
    return state
