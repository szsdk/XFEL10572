"""Publish checksummed accounting under the maintained REDU00 hit contract."""

import json
import shutil
from hashlib import sha256

import emcfile
import h5py
import numpy as np
import polars as pl
from inventory import (
    ASSETS,
    BASE,
    BEAM,
    CFG,
    CLEAN,
    CONFIG,
    PIPE,
    PROPOSAL,
    ROOT,
    inputs,
    sha,
)
from spb_pipeline.db.emc import BIN1_PIXELS, BIN4_PIXELS, EMCDatabase, build_database
from spb_pipeline.preprocessing.save_hits import DATA_PATH, hit_indices_from_vds
from spb_pipeline.vds.hit_flags import align_hit_flags, load_redu_hit_flags, redu_files

from xfel10572.raw_acquisition import read_raw_module


def run74(stage, sources):
    tag = "r0074"
    proc = CFG.metadata_dir / f"{tag}_proc.parquet"
    vds = CFG.vds_dir / "proc" / f"{tag}_proc.cxi"
    events = CFG.events_dir / f"{tag}_proc_events.h5"
    m = pl.read_parquet(proc)
    t, p = [m[c].to_numpy() for c in ("train_id", "pulse_id")]
    ids = (t << 12) | p
    assert np.all(p < 4096) and np.unique(ids).size == len(ids)
    assert np.array_equal(ids, m["frame_id"]) and np.array_equal(
        m["vds_id"], np.arange(len(ids))
    )
    assert m["run"].unique().to_list() == [74] and m["emc_id"].null_count() == len(ids)
    with h5py.File(vds) as f:
        assert np.array_equal(t, f["entry_1/trainId"]) and np.array_equal(
            p, f["entry_1/pulseId"]
        )
        assert f[DATA_PATH].shape == (len(ids), 16, 512, 128)
        assert not len(hit_indices_from_vds(f)) and not m["is_hit"].any()
    with h5py.File(events) as f:
        assert np.array_equal(t, f["entry_1/trainId"]) and np.array_equal(
            p, f["entry_1/pulseId"]
        )
    official = redu_files(PROPOSAL, 74)
    alternate = sorted((BEAM / "redu" / tag).glob("*REDU02*.h5"))
    for files in (official, alternate):
        tr, pu, flags = load_redu_hit_flags(files)
        np.testing.assert_array_equal(np.sort((tr << 12) | pu), np.sort(ids))
        aligned = align_hit_flags(t, p, tr, pu, flags)
        if files == official:
            assert not aligned.any()
        else:
            decisions = m.filter(aligned.astype(bool)).select(
                "run", "vds_id", "train_id", "pulse_id", "frame_id"
            )
            decisions.write_csv(stage / "alternative_redu02.csv")
    sources.update([proc, vds, events, *official, *alternate])
    for directory, pixels in [
        (CFG.emc_dir, BIN1_PIXELS),
        (CFG.emc_dir / "bin4", BIN4_PIXELS),
    ]:
        path = directory / "r0074.emc"
        assert emcfile.file_patterns(path).shape == (0, pixels)
        sources.add(path)

    # Count raw module support for every processed identity, including partial frames.
    directory = stage / "raw" / tag
    spans = pl.read_parquet(directory / "trains.parquet")
    patterns = pl.read_parquet(directory / "pulses.parquet")
    supports = (
        spans.join(patterns, on="pattern")
        .explode("pulse_ids")
        .group_by("train_id", "pulse_ids")
        .len("modules")
        .rename({"pulse_ids": "pulse_id"})
    )
    support = m.select("train_id", "pulse_id").join(
        supports, on=["train_id", "pulse_id"], how="left"
    )
    assert support["modules"].null_count() == 0
    return {
        "processed_frames": len(ids),
        "hit_selected": 0,
        "redu02_selected": decisions.height,
        "processed_partial_raw_modules": support.filter(pl.col.modules < 16).height,
        "missing_pulse_energy": int(m["pulse_energy_uJ"].is_nan().sum()),
    }


def resolve(row, stage, sources, verified74):
    run = row["run"]
    tag = f"r{run:04d}"
    proc = PROPOSAL / "proc" / tag
    corrected = list(proc.glob("*-AGIPD??-S*.h5"))
    flags = list(proc.glob("*-REDU00-S*.h5"))
    alternate = list((BEAM / "redu" / tag).glob("*REDU*.h5"))
    vds = CFG.vds_dir / "proc" / f"{tag}_proc.cxi"
    metadata = CFG.metadata_dir / f"{tag}_proc.parquet"
    events = CFG.events_dir / f"{tag}_proc_events.h5"
    native = CFG.emc_dir / f"{tag}.emc"
    binned = CFG.emc_dir / "bin4" / native.name
    dark = [
        d
        for d in (PROPOSAL / "usr/CalOutput/dark").glob("runs_*")
        if str(run) in d.name.split("_")[1:]
    ]
    constants = sorted(p for directory in dark for p in directory.glob("*/*.h5"))
    yaml = proc / "calibration_metadata_SPB_DET_AGIPD1M-1.yml"
    for directory in dark:
        sources.update(directory.glob("*/calibration_metadata*.yml"))
    if yaml.exists():
        sources.add(yaml)
    summary = {
        "proc_directory": proc.is_dir(),
        "corrected_chunks": len(corrected),
        "redu00_chunks": len(flags),
        "scratch_redu_chunks": len(alternate),
        "vds": vds.is_file(),
        "meta": metadata.is_file(),
        "events": events.is_file(),
        "native": native.is_file(),
        "bin4": binned.is_file(),
        "dark_constants_dir": str(dark[0]) if dark else None,
        "dark_constant_files": len(constants),
        "processed_frames": 0 if row["raw_directory"] else None,
        "hit_selected": None,
        "indexed_frames": 0,
        "calibration_report": None,
    }
    if run == 74:
        assert (
            corrected
            and flags
            and vds.is_file()
            and metadata.is_file()
            and events.is_file()
        )
        assert row["lit_device_selected"] == verified74["processed_frames"]
        summary.update(verified74)
        status = "zero_hits"
        reason = "REDU00, VDS, event identities, processed metadata and both empty EMC headers agree."
    else:
        assert not (
            corrected
            or flags
            or alternate
            or any(p.exists() for p in (vds, metadata, events, native, binned))
        )
        if not row["raw_directory"]:
            assert not proc.exists() and not (PROPOSAL / "red" / tag).exists()
            status = "blocked_missing_source"
            reason = "No facility raw/proc/red run or scratch reduction. Beam down in log. Acquisition and hits unknown."
        elif row["run_type"].startswith("AGIPD1M Dark"):
            status = "outside_dark"
            reason = "Gain-specific dark acquisition. Raw module/train locators available. No REDU00 hit decisions."
            if run == 254:
                reason += " Log flags possible shutter opening at start; dark suitability unverified."
        else:
            reports = sorted(
                (PROPOSAL / "usr/Reports" / tag).glob(
                    "*/AGIPD_Correct_and_Verify__sequences__*.rst"
                )
            )
            assert reports and yaml.is_file() and row["lit_device_selected"] == 0
            sources.update(reports)
            summary["calibration_report"] = str(reports[0].parent)
            if row["raw_stored_frames"] == 0:
                assert all(
                    "No trains available to correct" in p.read_text() for p in reports
                )
                status = "empty_detector"
                reason = "All raw module image indexes empty. Calibration reports no trains available to correct."
            else:
                assert all("No lit frames identified" in p.read_text() for p in reports)
                status = "no_lit_frames"
                reason = "Raw module rows retained. LITFRM selected none; facility correction skipped every sequence."
    sample = None
    if row["raw_stored_frames"]:
        directory = stage / "raw" / tag
        span = pl.read_parquet(directory / "trains.parquet").row(0, named=True)
        patterns = pl.read_parquet(directory / "pulses.parquet")
        pulse = patterns.filter(pl.col.pattern == span["pattern"])["pulse_ids"][0][0]
        image = read_raw_module(stage, run, span["train_id"], pulse, span["module"])
        assert image.shape == (2, 512, 128)
        sample = {
            "run": run,
            "train_id": span["train_id"],
            "pulse_id": pulse,
            "module": span["module"],
            "raw_module_sha256": sha256(image.tobytes()).hexdigest(),
        }
    return row | summary | {"status": status, "reason": reason}, sample


def finish(stage, output):
    stage, output = stage.resolve(), output.resolve()
    if (
        stage.parent != ROOT
        or output.parent != ROOT
        or stage == output
        or output.exists()
        or (stage / "SHA256SUMS").exists()
    ):
        raise ValueError(
            "Use a fresh destination and a sibling acquisition stage under the study root"
        )
    baseline, missing = inputs()
    acquisitions = pl.read_csv(stage / "acquisition.csv")
    runs = missing.join(acquisitions, on="run", validate="1:1").sort("run")
    assert runs.height == acquisitions.height == 51
    sources = {
        BASE,
        CONFIG,
        CFG.run_database_path,
        ASSETS / "run_info.csv",
        CFG.detector_file,
        CFG.reconstruction_detector_file,
        *(
            CLEAN / n
            for n in ("release.json", "README.md", "runs.csv", "index.parquet")
        ),
    }
    for path in [
        "db/emc.py",
        "db/run_info.py",
        "preprocessing/vds_metadata.py",
        "vds/hit_flags.py",
        "preprocessing/save_hits.py",
    ]:
        sources.add(PIPE / "src/spb_pipeline" / path)
    verified = run74(stage, sources)
    records, checks = [], []
    for row in runs.iter_rows(named=True):
        record, sample = resolve(row, stage, sources, verified)
        records.append(record)
        if sample:
            checks.append(sample)
    table = pl.DataFrame(records, infer_schema_length=None)
    table.write_csv(stage / "runs.csv")
    pl.DataFrame(checks).write_csv(stage / "raw_reader_checks.csv")
    combined = build_database(CFG, stage / "db.parquet")
    db = pl.read_parquet(combined)
    assert db.schema == baseline.schema and db.equals(baseline)
    snapshot = stage / "baseline.parquet"
    shutil.copyfile(BASE, snapshot)
    assert sha(snapshot) == sha(BASE)
    snapshot.chmod(0o440)
    selected = db[[0, db.height - 1]].select("frame_id")
    native = EMCDatabase(CFG.emc_dir, BIN1_PIXELS, db).query(selected)
    coarse = EMCDatabase(CFG.emc_dir / "bin4", BIN4_PIXELS, db).query(selected)
    for i in range(selected.height):
        np.testing.assert_array_equal(
            native[i].reshape(16, 128, 4, 32, 4).sum(axis=(2, 4)).ravel(), coarse[i]
        )
    metadata = pl.read_parquet(CLEAN / "index.parquet")
    assert db.join(metadata.select(db.columns), on=db.columns, how="anti").is_empty()
    assert metadata.height == db.height and not metadata["sample"].null_count()
    stats = {
        "indexed_frames": db.height,
        "indexed_runs": db["run"].n_unique(),
        "new_frames": 0,
        "new_runs": 0,
        "metadata_runs": 447,
        "outcomes": table.group_by("status").len().sort("status").to_dicts(),
        "baseline_reader_frame_ids": selected["frame_id"].to_list(),
        "raw_reader_checks": len(checks),
        "run74": verified,
    }
    (stage / "validation.json").write_text(json.dumps(stats, indent=2) + "\n")
    (stage / "sources.json").write_text(
        json.dumps({str(p): sha(p) for p in sorted(sources)}, indent=2) + "\n"
    )
    products = [
        p for p in sorted(stage.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"
    ]
    (stage / "SHA256SUMS").write_text(
        "".join(f"{sha(p)}  {p.relative_to(stage)}\n" for p in products)
    )
    stage.rename(output)
    print(json.dumps(stats, indent=2))
