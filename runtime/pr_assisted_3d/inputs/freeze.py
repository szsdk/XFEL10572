"""Build and audit the frozen bp30 measurement and partition manifests."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import emcfile as ef
import numpy as np
import polars as pl
from spb_pipeline.db import load_run_info, scan_frame_metadata
from spb_pipeline.db.run_info import build_run_info
from spb_pipeline.vds.pump_laser import normalize_scheme, states_for_pulses

from xfel10572.emc_source import BEAM
from xfel10572.pr3d.inputs import (
    DEFAULT_RELEASE,
    DETECTOR_FILES,
    FRAME_KEYS,
    PARTITION_FILES,
    PIXEL_COUNTS,
    SCHEMA_VERSION,
    InputRelease,
    detector_support,
    sha256,
    verify_sha256,
)

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
IDENTITY = (*FRAME_KEYS, "train_id", "pulse_id")
TRAIN = ("run", "train_id")
RUN_METADATA = ("pump_laser_scheme", "delay_ps", "laser_fluence_mj_cm2", "transmission")
FRAME_METADATA = (
    *IDENTITY,
    "vds_id",
    "pump_laser_on",
    "pump_laser_scheme",
    "pulse_energy_uJ",
)
NATIVE_BLOCKS = (16, 128, 4, 32, 4)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def file_record(path, digest=None):
    if digest is not None:
        verify_sha256(path, digest)
    return {
        "path": str(path),
        "resolved_path": str(path.resolve(strict=True)),
        "sha256": digest if digest is not None else sha256(path),
    }


def reviewed_inputs(assets, config):
    results = assets / "results"
    current = results / "tsne_2d_emc/cleanup-v2-reject388-r40-400"
    mask_release = results / "bin4_cleanup/v2/release.json"
    event_file = results / "bin4_cleanup/v3/asic-decisions.parquet"
    sources = {
        file: file_record(results / file, digest)
        for file, digest in config["reviewed_releases"].items()
    }
    selection_release = json.loads((current / "inputs.json").read_text())
    v2 = json.loads(mask_release.read_text())
    v1_path = Path(v2["v1_release"])
    sources["v1_measurement_hashes"] = file_record(v1_path, v2["v1_release_sha256"])
    v1 = json.loads(v1_path.read_text())
    products = selection_release["products"]

    selected = current / "bp30/selection.parquet"
    excluded = current / "excluded.parquet"
    for name in ("bp30/selection.parquet", "excluded.parquet"):
        sources[name] = file_record(current / name, products[name])
    for binning, name in DETECTOR_FILES.items():
        path = current / "bp30" / name
        digest = v2["artifact_sha256"][f"detectors/bp30/{name}"]
        require(
            digest == products[f"bp30/{name}"],
            f"Inconsistent bin{binning} detector hashes",
        )
        sources[name] = file_record(path, digest)

    events = pl.read_parquet(event_file, columns=[*IDENTITY, "confirmed_event"])
    confirmed = events.filter(pl.col.confirmed_event).select(IDENTITY)
    removed = pl.read_parquet(excluded, columns=IDENTITY)
    require(
        confirmed.height == removed.height == config["global_excluded_frames"]
        and confirmed["frame_id"].n_unique() == confirmed.height
        and confirmed.sort("frame_id").equals(removed.sort("frame_id")),
        "CNI-151 exclusions differ from the CNI-149 confirmed identity list",
    )
    return (
        pl.read_parquet(selected, columns=IDENTITY),
        removed,
        sources,
        selection_release["sources"],
        v1["input_sha256"],
        v2,
    )


def source_metadata(assets, config, selected, removed, hashes, sources):
    run_log = assets / "run_info.csv"
    run_db = BEAM / "vds/run_sample_info.parquet"
    emc_db = BEAM / "emc/db.parquet"
    sources["run_log"] = file_record(run_log, config["run_log_sha256"])
    sources["run_database"] = file_record(run_db, config["run_database_sha256"])
    sources["emc_index"] = file_record(emc_db, hashes[str(emc_db)])

    fields = ("run", "sample", *RUN_METADATA)
    typed = (
        load_run_info(run_db)
        .filter(pl.col.sample == config["sample_label"])
        .select(fields)
    )
    logged = (
        build_run_info(run_log)
        .filter(pl.col.sample == config["sample_label"])
        .select(fields)
    )
    require(
        typed.equals(logged),
        "bp30 sample or experimental metadata differs from the run log",
    )
    full = (
        pl.read_parquet(emc_db, columns=FRAME_KEYS)
        .join(typed.select("run"), on="run", how="semi")
        .sort("run", "emc_id")
    )
    runs = full["run"].unique().sort().to_list()
    require(
        runs == typed["run"].to_list(), "bp30 run metadata has missing measurement runs"
    )
    require(
        not any(full.null_count().row(0))
        and full["frame_id"].n_unique() == full.height
        and full.select("run", "emc_id").unique().height == full.height,
        "Null or ambiguous run-local or canonical keys",
    )
    frames = []
    per_run = {}
    for run, rows in full.group_by("run", maintain_order=True):
        (run,) = run
        require(
            np.array_equal(rows["emc_id"], np.arange(rows.height)),
            f"Broken EMC offsets in r{run}",
        )
        metadata = BEAM / f"vds/r{run:04d}_proc.parquet"
        per_run[str(run)] = {
            "vds_metadata": file_record(metadata, hashes[str(metadata)])
        }
        vds = (
            scan_frame_metadata(metadata.parent, [run])
            .with_row_index("_row")
            .filter(pl.col.emc_id.is_not_null())
            .select(*FRAME_METADATA, "_row")
            .collect()
            .sort("emc_id")
        )
        require(
            vds.select(FRAME_KEYS).equals(rows), f"VDS and EMC rows differ in r{run}"
        )
        require(
            not any(vds.select(*IDENTITY, "vds_id").null_count().row(0))
            and np.array_equal(vds["vds_id"], vds["_row"]),
            f"VDS row IDs missing or out of order in r{run}",
        )
        trains, pulses = vds["train_id"].to_numpy(), vds["pulse_id"].to_numpy()
        require(
            (pulses < 4096).all()
            and (trains <= np.iinfo(np.uint64).max >> 12).all()
            and np.array_equal(vds["frame_id"], (trains << 12) | pulses),
            f"Noncanonical frame IDs in r{run}",
        )
        info = typed.filter(pl.col.run == run).row(0, named=True)
        scheme = normalize_scheme(info["pump_laser_scheme"])
        states = states_for_pulses(pulses, scheme)
        expected = pl.Series(
            "pump_laser_on",
            [None if state < 0 else bool(state) for state in states],
            dtype=pl.Boolean,
        )
        require(
            vds["pump_laser_scheme"].unique().to_list() == [scheme.name]
            and vds["pump_laser_on"].equals(expected),
            f"Pulse schedule and VDS pump metadata disagree in r{run}",
        )
        frames.append(vds.drop("_row"))
    frames = pl.concat(frames).join(
        typed.drop("sample", "pump_laser_scheme"),
        on="run",
        validate="m:1",
        maintain_order="left",
    )
    bp30_excluded = removed.join(typed.select("run"), on="run", how="semi")
    require(
        selected.height == config["inventory_frames"]
        and bp30_excluded.height == config["excluded_frames"]
        and frames.height == selected.height + bp30_excluded.height,
        "Unexpected bp30 inventory or exclusion totals",
    )
    expected_selection = frames.select(IDENTITY).join(
        bp30_excluded, on=IDENTITY, how="anti", maintain_order="left"
    )
    require(
        selected.equals(expected_selection),
        "Current bp30 inventory differs from ordered EMC minus exclusions",
    )
    frames = frames.join(
        bp30_excluded.with_columns(pl.lit(True).alias("excluded_asic72")),
        on=IDENTITY,
        how="left",
        validate="1:1",
        maintain_order="left",
    ).with_columns(pl.col.excluded_asic72.fill_null(False))
    return full, frames, per_run


def bind_measurements(per_run, full, hashes, native_hashes):
    for (run,), rows in full.group_by("run", maintain_order=True):
        for binning, directory in ((1, BEAM / "emc"), (4, BEAM / "emc/bin4")):
            path = directory / f"r{run:04d}.emc"
            digest = native_hashes[str(path)]
            if binning == 4:
                require(
                    digest == hashes[str(path)],
                    f"Reviewed bin4 hashes disagree for r{run}",
                )
            per_run[str(run)][f"bin{binning}"] = file_record(path, digest)
            raw = ef.file_patterns(path)
            require(
                raw.shape == (rows.height, PIXEL_COUNTS[binning]),
                f"Header and index disagree for {path}",
            )


def audit_detectors(sources, v2, radius):
    originals = {
        1: ("det_260626_v3.h5", "source_native_sha256"),
        4: ("det_260626_v3_bin4.h5", "source_bin4_sha256"),
    }
    detectors = {}
    report = {}
    for binning, (original, key) in originals.items():
        reference = BEAM / "geom" / original
        sources[f"original_bin{binning}_geometry"] = file_record(reference, v2[key])
        reviewed = ef.detector(
            Path(sources[DETECTOR_FILES[binning]]["path"]), normalize=False
        )
        baseline = ef.detector(reference, normalize=False)
        require(
            np.array_equal(baseline.coor, reviewed.coor)
            and np.array_equal(baseline.factor, reviewed.factor)
            and baseline.detd == reviewed.detd
            and baseline.ewald_rad == reviewed.ewald_rad
            and np.isin(reviewed.mask, [0, 2]).all()
            and not ((baseline.mask != 0) & (reviewed.mask == 0)).any(),
            f"Reviewed bin{binning} detector differs beyond additional exclusions",
        )
        good = reviewed.mask == 0
        support = detector_support(reviewed, radius)
        require(
            np.isfinite(reviewed.coor).all()
            and np.isfinite(reviewed.factor[good]).all()
            and (reviewed.factor[good] > 0).all(),
            f"Invalid bin{binning} coordinates or exposure",
        )
        report[f"bin{binning}"] = {
            "pixels": reviewed.num_pix,
            "good": int(good.sum()),
            "masked": int((~good).sum()),
            "annulus_pixels": int(support.sum()),
            "annulus_exposure_sum": float(reviewed.factor[support].sum()),
            "stored_exposure_mean": float(reviewed.factor.mean()),
            "detector_distance": reviewed.detd,
            "ewald_radius": reviewed.ewald_rad,
        }
        detectors[binning] = reviewed
    native, coarse = detectors[1], detectors[4]
    np.testing.assert_array_equal(
        native.coor.reshape(*NATIVE_BLOCKS, 3).mean(axis=(2, 4)).reshape(-1, 3),
        coarse.coor,
    )
    np.testing.assert_array_equal(
        native.factor.reshape(NATIVE_BLOCKS).sum(axis=(2, 4)).ravel(), coarse.factor
    )
    np.testing.assert_array_equal(
        (native.mask == 0).reshape(NATIVE_BLOCKS).all(axis=(2, 4)).ravel(),
        coarse.mask == 0,
    )
    matched = np.repeat(
        np.repeat(
            detector_support(coarse, radius).reshape(16, 128, 32),
            4,
            axis=1,
        ),
        4,
        axis=2,
    ).ravel()
    require(
        (native.mask[matched] == 0).all(),
        "Coarse support includes masked native pixels",
    )
    report["bin1"]["native_sites_under_bin4_annulus"] = int(matched.sum())
    return coarse, report


def assign_partitions(frames, salt):
    eligible = frames.filter(~pl.col.excluded_asic72 & ~pl.col.pump_laser_on)
    labels = []
    for (run,), rows in eligible.group_by("run"):
        trains = sorted(
            rows["train_id"].unique(),
            key=lambda train: hashlib.sha256(f"{salt}:{run}:{train}".encode()).digest(),
        )
        require(
            len(trains) >= len(PARTITION_FILES),
            f"Too few eligible trains to split r{run}",
        )
        buckets = tuple(PARTITION_FILES)
        for rank, train in enumerate(trains):
            partition, stream = buckets[rank % len(buckets)]
            labels.append((run, train, partition, stream))
    assignments = pl.DataFrame(
        labels,
        schema={
            "run": pl.Int16,
            "train_id": pl.UInt64,
            "partition": pl.String,
            "stream": pl.String,
        },
        orient="row",
    )
    labeled = frames.join(
        assignments, on=TRAIN, how="left", validate="m:1", maintain_order="left"
    )
    return labeled.with_columns(
        pl.when(~pl.col.excluded_asic72 & ~pl.col.pump_laser_on)
        .then(pl.col(name))
        .otherwise(None)
        .alias(name)
        for name in ("partition", "stream")
    )


def write_coverage(path, frames):
    grouped = (
        frames.group_by(
            "run",
            "pump_laser_scheme",
            "delay_ps",
            "laser_fluence_mj_cm2",
            "pump_laser_on",
            "excluded_asic72",
            "partition",
            "stream",
        )
        .agg(
            frames=pl.len(),
            trains=pl.col.train_id.n_unique(),
            pulses=pl.col.pulse_id.n_unique(),
            missing_pulse_energy=pl.col.pulse_energy_uJ.is_null().sum(),
            nonpositive_or_nonfinite_pulse_energy=(
                (pl.col.pulse_energy_uJ <= 0) | ~pl.col.pulse_energy_uJ.is_finite()
            ).sum(),
        )
        .sort("run", "excluded_asic72", "pump_laser_on", "partition", "stream")
    )
    grouped.write_csv(path / "coverage.csv")
    (
        frames.group_by(
            "run", "pulse_id", "pump_laser_on", "excluded_asic72", "partition", "stream"
        )
        .agg(frames=pl.len())
        .sort(
            "run", "pulse_id", "excluded_asic72", "pump_laser_on", "partition", "stream"
        )
        .write_csv(path / "coverage_pulses.csv")
    )


def audit_counts(release, coarse, radius):
    pixels = detector_support(coarse, radius)
    evidence = []
    for partition, stream in PARTITION_FILES:
        if partition == "evaluation":
            continue
        source = release.open(partition, stream, radius=radius)
        # Request the first and last eligible EMC row per run in reversed run
        # and row order so a silently sorted reader would fail the check.
        probe = (
            source.frames.group_by("run")
            .agg(
                pl.col.emc_id.first().alias("first"), pl.col.emc_id.last().alias("last")
            )
            .unpivot(on=["first", "last"], index="run", value_name="emc_id")
            .select("run", "emc_id")
            .unique()
            .join(
                source.frames.select(FRAME_KEYS),
                on=["run", "emc_id"],
                validate="1:1",
            )
            .sort("run", "emc_id", descending=True)
        )
        counts, detector, ids = source.read(probe)
        np.testing.assert_array_equal(ids, probe["frame_id"])
        np.testing.assert_array_equal(source.pixels, pixels)
        np.testing.assert_array_equal(detector.factor, coarse.factor[pixels])
        np.testing.assert_array_equal(detector.coor, coarse.coor[pixels])
        for (run,), rows in probe.with_row_index("_batch_row").group_by("run"):
            native = ef.file_patterns(
                Path(release.manifest["runs"][str(run)]["bin1"]["path"])
            )
            binned = ef.file_patterns(
                Path(release.manifest["runs"][str(run)]["bin4"]["path"])
            )
            for row in rows.iter_rows(named=True):
                local = row["emc_id"]
                direct = binned[local]
                direct_native = (
                    native[local].reshape(NATIVE_BLOCKS).sum(axis=(2, 4)).ravel()
                )
                np.testing.assert_array_equal(direct, direct_native)
                np.testing.assert_array_equal(counts[row["_batch_row"]], direct[pixels])
                require(
                    (direct >= 0).all(), f"Negative count in frame {row['frame_id']}"
                )
                evidence.append(
                    {
                        **{key: row[key] for key in FRAME_KEYS},
                        "partition": partition,
                        "stream": stream,
                        "full_recorded_photons": int(direct.sum()),
                        "supported_recorded_photons": int(direct[pixels].sum()),
                    }
                )
    evidence = pl.DataFrame(evidence, schema_overrides={"frame_id": pl.UInt64})
    evidence.sort("run", "emc_id").write_csv(release.path / "count_checks.csv")
    return evidence.height


def revision(command, cwd):
    return subprocess.check_output(["git", *command], cwd=cwd, text=True).strip()


def code_provenance(config_file):
    import spb_pipeline

    pipeline = Path(spb_pipeline.__file__).resolve().parents[2]
    pipeline_source = pipeline / "src/spb_pipeline"
    external = ("db/emc.py", "db/frames.py", "db/run_info.py", "vds/pump_laser.py")
    require(
        not revision(
            ["status", "--porcelain", "--untracked-files=no", "--", pipeline_source],
            pipeline,
        ),
        "Maintained reader sources have local modifications",
    )
    paths = [
        PROJECT / "uv.lock",
        PROJECT / "pyproject.toml",
        PROJECT / "src/xfel10572/pr3d/inputs.py",
        HERE / "freeze.py",
    ]
    require(
        not revision(
            ["status", "--porcelain", "--untracked-files=no", "--", *paths], PROJECT
        ),
        "Commit the freezer and loader before generating the release",
    )
    return {
        "project_commit": revision(["rev-parse", "HEAD"], PROJECT),
        "project_files": {
            str(path.relative_to(PROJECT)): sha256(path) for path in paths
        },
        "configuration": file_record(config_file),
        "pipeline_commit": revision(["rev-parse", "HEAD"], pipeline),
        "pipeline_files": {
            name: file_record(pipeline_source / name) for name in external
        },
        "python": sys.version,
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("emcfile", "h5py", "numpy", "polars")
        },
    }


def freeze(assets, out, config_file):
    config = json.loads(config_file.read_text())
    code = code_provenance(config_file)
    if out.exists():
        raise FileExistsError(f"Use a fresh release directory: {out}")
    selected, removed, sources, hashes, native_hashes, v2 = reviewed_inputs(
        assets, config
    )
    full, frames, per_run = source_metadata(
        assets, config, selected, removed, hashes, sources
    )
    bind_measurements(per_run, full, hashes, native_hashes)
    radius = tuple(config["default_radius"])
    coarse, detector_report = audit_detectors(sources, v2, radius)
    inventory = assign_partitions(frames, config["partition_salt"])
    eligible = (~pl.col.excluded_asic72 & ~pl.col.pump_laser_on).fill_null(False)
    require(
        inventory.select((pl.col.partition.is_not_null() == eligible).all()).item(),
        "Partition eligibility differs from the confirmed scheduled pump-off criteria",
    )

    eligible_runs = set(inventory.filter(eligible)["run"])
    runs_without_eligible_frames = sorted(set(full["run"]) - eligible_runs)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".inputs-", dir=out.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        full.write_parquet(stage / "source_index.parquet")
        inventory.write_parquet(stage / "inventory.parquet")
        for detector_file in DETECTOR_FILES.values():
            shutil.copyfile(sources[detector_file]["path"], stage / detector_file)
            verify_sha256(stage / detector_file, sources[detector_file]["sha256"])
        partitions = {}
        for (partition, stream), name in PARTITION_FILES.items():
            rows = inventory.filter(
                pl.col.partition == partition, pl.col.stream.eq_missing(stream)
            )
            require(set(rows["run"]) == eligible_runs, f"{name} lost an eligible run")
            rows.drop("excluded_asic72").write_parquet(stage / name)
            partitions[name] = {
                "frames": rows.height,
                "trains": rows.select(TRAIN).unique().height,
                "pulses": rows["pulse_id"].n_unique(),
                "runs": rows["run"].n_unique(),
            }
        write_coverage(stage, inventory)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "sample_key": config["sample_key"],
            "configuration": config,
            "measurement_directories": {
                "bin1": str(BEAM / "emc"),
                "bin4": str(BEAM / "emc/bin4"),
            },
            "sources": sources,
            "runs": per_run,
            "partitions": partitions,
            "detectors": detector_report,
            "code": code,
            "artifacts": {p.name: sha256(p) for p in sorted(stage.iterdir())},
        }
        write_json(stage / "manifest.json", manifest)
        probes = audit_counts(InputRelease(stage), coarse, radius)
        manifest["audit"] = {
            "indexed_frames": full.height,
            "confirmed_exclusions": config["excluded_frames"],
            "current_inventory_frames": selected.height,
            "pump_on_retained": inventory.filter(
                ~pl.col.excluded_asic72 & pl.col.pump_laser_on
            ).height,
            "pump_unknown_retained": inventory.filter(
                ~pl.col.excluded_asic72 & pl.col.pump_laser_on.is_null()
            ).height,
            "ground_state_frames": sum(p["frames"] for p in partitions.values()),
            "runs_without_eligible_frames": runs_without_eligible_frames,
            "decoded_count_probes": probes,
            "decoded_evaluation_probes": 0,
        }
        manifest["artifacts"]["count_checks.csv"] = sha256(stage / "count_checks.csv")
        write_json(stage / "manifest.json", manifest)
        checksums = {
            **manifest["artifacts"],
            "manifest.json": sha256(stage / "manifest.json"),
        }
        (stage / "SHA256SUMS").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items()))
        )
        stage.rename(out)
    print(json.dumps({"audit": manifest["audit"], "partitions": partitions}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    args = parser.parse_args()
    out = args.output or args.assets / DEFAULT_RELEASE.relative_to("assets")
    require(
        out.resolve().is_relative_to(args.assets.resolve()),
        "Output must be under assets/",
    )
    freeze(args.assets.resolve(), out.absolute(), args.config.resolve())


if __name__ == "__main__":
    main()
