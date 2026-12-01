"""Audit indexed AGIPD image slices and lit-frame decisions in facility HDF5."""

from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np
import polars as pl

PROPOSAL = Path("/gpfs/exfel/exp/SPB/202601/p010572")
LIT = "SPB_IRU_AGIPD1M1/REDU/LITFRM:output/data"


def feed(digest, name, values):
    """Fingerprint a named, typed array including its dimensions."""
    digest.update(f"{name}:{values.dtype}:{values.shape}\n".encode())
    digest.update(values.tobytes())


def image_chunk(path, module, patterns, spans):
    source = f"SPB_DET_AGIPD1M-1/DET/{module}CH0:xtdf/image"
    seq = int(path.stem.split("-S")[-1])
    digest = sha256()
    with h5py.File(path) as f:
        image = f[f"INSTRUMENT/{source}"]
        data = image["data"]
        # The physical first dimension includes HDF5 allocation padding.
        vectors = {k: f[f"INDEX/{k}"][:] for k in ("trainId", "flag")}
        for k in ("first", "count"):
            vectors[k] = f[f"INDEX/{source}/{k}"][:]
        for k in ("trainId", "pulseId"):
            vectors["image/" + k] = image[k][:].ravel()
        for k, v in vectors.items():
            feed(digest, k, v)
        train = vectors["trainId"]
        valid = (vectors["flag"] == 1) & (train != 0)
        first = vectors["first"]
        count = vectors["count"]
        stored = valid & (count > 0)
        pieces = []
        for tid, offset, n in zip(
            train[stored], first[stored], count[stored], strict=True
        ):
            sl = slice(int(offset), int(offset + n))
            pulse = vectors["image/pulseId"][sl].astype("<u2")
            assert sl.stop <= len(data) and len(pulse) == n
            assert np.all(vectors["image/trainId"][sl] == tid)
            assert np.all(vectors["image/pulseId"][sl] == pulse) and np.all(
                pulse < 4096
            )
            pattern = patterns.setdefault(pulse.tobytes(), len(patterns))
            spans.append((module, seq, int(tid), sl.start, int(n), pattern))
            pieces.append((tid.astype("uint64") << 12) | pulse.astype("uint64"))
        result = np.concatenate(pieces) if pieces else np.empty(0, dtype="uint64")
        return result, {
            "module": module,
            "sequence": seq,
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "physical_rows": len(data),
            "valid_image_rows": len(result),
            "valid_daq_trains": int(valid.sum()),
            "identity_sha256": digest.hexdigest(),
        }


def lit_decisions(raw):
    """Count device-reported frames before raw pulse reduction on valid DA trains."""
    counts = {"lit_device_trains": 0, "lit_device_frames": 0, "lit_device_selected": 0}
    files = []
    for first in sorted(raw.glob("*-DA??-S00000.h5")):
        with h5py.File(first) as f:
            if "INSTRUMENT/" + LIT not in f:
                continue
        for path in sorted(raw.glob(first.name.replace("S00000", "S*"))):
            with h5py.File(path) as f:
                digest = sha256()
                idx = f["INDEX/" + LIT]
                g = f["INSTRUMENT/" + LIT]
                arrays = {k: f["INDEX/" + k][:] for k in ("trainId", "flag")}
                arrays.update({k: idx[k][:] for k in ("first", "count")})
                arrays.update({k: g[k][:] for k in ("nFrame", "dataFramePattern")})
                arrays["deviceTrainId"] = g["trainId"][:]
                for k, v in arrays.items():
                    feed(digest, k, v)
                present = (
                    (arrays["flag"] == 1)
                    & (arrays["trainId"] != 0)
                    & (arrays["count"] > 0)
                )
                assert np.all(arrays["count"][present] == 1)
                offset = arrays["first"][present]
                assert np.array_equal(
                    arrays["trainId"][present], arrays["deviceTrainId"][offset]
                )
                n = arrays["nFrame"][offset]
                flags = arrays["dataFramePattern"][offset]
                assert np.all(n <= flags.shape[1])
                mask = np.arange(flags.shape[1])[None, :] < n[:, None]
                counts["lit_device_trains"] += len(offset)
                counts["lit_device_frames"] += int(n.sum())
                counts["lit_device_selected"] += int(np.count_nonzero(flags[mask]))
                files.append({"path": str(path), "identity_sha256": digest.hexdigest()})
    return (counts if files else dict.fromkeys(counts)), files


def audit_raw(item):
    run, stage = item
    tag = f"r{run:04d}"
    raw = PROPOSAL / "raw" / tag
    patterns, spans, files, modules = {}, [], [], []
    for module in range(16):
        chunks = []
        for path in sorted(raw.glob(f"RAW-*-AGIPD{module:02d}-S*.h5")):
            ids, record = image_chunk(path, module, patterns, spans)
            chunks.append(ids)
            files.append(record)
        ids = np.concatenate(chunks) if chunks else np.empty(0, dtype="uint64")
        assert len(np.unique(ids)) == len(ids), (
            run,
            module,
            "duplicate detector identity",
        )
        modules.append(ids)
    union, nmods = np.unique(np.concatenate(modules), return_counts=True)
    stats = {
        "raw_directory": raw.is_dir(),
        "raw_chunks": len(files),
        "raw_modules": len({r["module"] for r in files}),
        "raw_stored_frames": len(union) if files else None,
        "raw_complete_frames": int((nmods == 16).sum()) if files else None,
        "raw_trains": len(np.unique(union >> 12)) if files else None,
        "first_frame_id": int(union.min()) if union.size else None,
        "last_frame_id": int(union.max()) if union.size else None,
    }
    if files:
        dest = stage / "raw" / tag
        dest.mkdir(parents=True)
        pl.DataFrame(files).write_csv(dest / "chunks.csv")
        pl.DataFrame(
            spans,
            schema={
                "module": pl.UInt8,
                "sequence": pl.UInt16,
                "train_id": pl.UInt64,
                "first": pl.UInt64,
                "count": pl.UInt16,
                "pattern": pl.UInt16,
            },
            orient="row",
        ).write_parquet(dest / "trains.parquet")
        pl.DataFrame(
            [(i, np.frombuffer(buf, "<u2").tolist()) for buf, i in patterns.items()],
            schema={"pattern": pl.UInt16, "pulse_ids": pl.List(pl.UInt16)},
            orient="row",
        ).write_parquet(dest / "pulses.parquet")
    counts, decisions = lit_decisions(raw)
    if decisions:
        pl.DataFrame(decisions).write_csv(dest / "lit_sources.csv")
    return run, stats | counts
