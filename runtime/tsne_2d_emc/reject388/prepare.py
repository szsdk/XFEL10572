"""Publish a checked v2-mask selection and CNI-148 G0 membership on shared storage."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from xfel10572.emc_source import RESULTS, SAMPLES

BASE = RESULTS.resolve() / "cleanup-v2-r40-400"
ROOT = BASE.with_name("cleanup-v2-reject388-r40-400")
CLEAN = BASE.parent.parent / "bin4_cleanup"
DIAG = CLEAN.parent / "asic_cleanup/v3"
EXPECTED = {
    "bp20": (94060, 103),
    "bp30": (155973, 106),
    "rods": (432696, 76),
    "spheres": (207409, 95),
    "polystyrene": (519, 5),
    "agbe": (2196, 3),
    "agcube": (5038, 0),
}
KEYS = ["frame_id", "run", "emc_id", "train_id", "pulse_id", "cohort"]
PINS = {
    CLEAN
    / "v2/release.json": "20e0154447d07959faec3a846fa2f2f97348612115f686d3e518b1235b2454d9",
    CLEAN
    / "v3/release.json": "4bfc7c69479d9e7a7d621d4830505bf2f3262c29c870d2ec79d6064afc2c33fa",
    CLEAN
    / "v3/asic-decisions.parquet": "ce528da37973d33d3f80df6288db06bf76570b74b438880e1074f36dd36ccc15",
    BASE
    / "inputs.json": "85ca01fff7517c1854f856c255d446b75e96240cc6852802a90e6f4d0bc924e6",
    BASE
    / "artifacts.sha256": "032064f52b8e1104273111dd6f24de10a5a2a80ea30f63e809ece126a344eb04",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(item):
    path, expected = item
    if digest(path) != expected:
        raise ValueError(f"Fingerprint mismatch for {path}")


def inputs():
    for item in PINS.items():
        verify(item)
    manifest = json.loads((CLEAN / "v3/release.json").read_text())
    assert manifest["code_revision"] == "7707b6f3d08747941848d52bf336eb984747afd6"
    pins = dict(PINS)
    pins[DIAG / "SHA256SUMS"] = manifest["diagnostics_sha256"]
    verify((DIAG / "SHA256SUMS", manifest["diagnostics_sha256"]))
    for root, manifest_name in [(DIAG, "SHA256SUMS"), (BASE, "artifacts.sha256")]:
        for line in (root / manifest_name).read_text().splitlines():
            sha, rel = line.split(maxsplit=1)
            if (
                rel in {"candidate-events.parquet", "training-attribution.parquet"}
                or "/chunks/" in rel
            ):
                pins[root / rel] = sha
    pins.update(
        {Path(p): h for p, h in json.loads((BASE / "inputs.json").read_text()).items()}
    )
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(verify, pins.items()))
    return {str(p): h for p, h in pins.items()}


def build(dest, pins):
    baseline = pl.read_parquet(CLEAN / "v2/coverage.parquet")
    decisions = pl.read_parquet(CLEAN / "v3/asic-decisions.parquet")
    for table in (baseline, decisions):
        assert (
            len(table) == table["frame_id"].n_unique() == 897891
            and not table["frame_id"].has_nulls()
        )
    assert baseline.join(decisions, on=KEYS, how="anti").is_empty()
    excluded = decisions.filter(pl.col.confirmed_event).select(KEYS).unique()
    assert len(excluded) == 388
    candidates = pl.read_parquet(DIAG / "candidate-events.parquet")
    evidence = candidates.filter(
        (pl.col.asic == 72)
        & (pl.col.ratio >= 20)
        & (pl.col.occupied >= 1500)
        & (pl.col.photons <= 1.12 * pl.col.occupied)
    )
    assert (
        len(evidence) == 388 and excluded.join(evidence, on=KEYS, how="anti").is_empty()
    )
    cols = ["asic", "ratio", "excess", "occupied", "photons"]
    flags = baseline.join(
        decisions.select(
            KEYS
            + [
                "confirmed_event",
                "matched_control",
                "bright_outside",
                "asic72_v2",
                "asic72_v3",
                "removed_40_400_delta",
                "lost_worker_sites",
            ]
        ),
        on=KEYS,
        validate="1:1",
        maintain_order="left",
    ).with_columns(
        pl.col.confirmed_event.alias("rejected"),
        pl.when(pl.col.confirmed_event)
        .then(pl.lit("confirmed ASIC-72 excursion"))
        .otherwise(pl.col.decision)
        .alias("decision"),
    )
    assert flags["frame_id"].equals(baseline["frame_id"])
    flags.write_parquet(dest / "coverage.parquet")
    flags.filter(pl.col.rejected).join(
        evidence.select(KEYS + cols), on=KEYS, validate="1:1"
    ).write_parquet(dest / "excluded.parquet")
    other = candidates.filter(pl.col.ratio >= 20).join(
        excluded, on="frame_id", how="anti"
    )
    other.write_parquet(dest / "unconfirmed-high-ratio.parquet")
    for name, keys in {
        "coverage": ["cohort"],
        "conditions": [
            "cohort",
            "run",
            "pulse_id",
            "pump_laser_on",
            "delay_ps",
            "laser_fluence_mj_cm2",
        ],
    }.items():
        keep = ~pl.col.rejected
        flags.group_by(keys).agg(
            pl.len().alias("baseline"),
            pl.col.rejected.sum().alias("excluded"),
            keep.sum().alias("retained"),
            pl.col.worker_pixels.filter(~keep).sum().alias("excluded_pixel_frames"),
            pl.col.clean_photons_40_400.filter(~keep).sum().alias("excluded_photons"),
            pl.col.lost_worker_sites.sum().alias("v3_mask_lost_pixel_frames"),
            pl.col.removed_40_400_delta.sum().alias("v3_mask_lost_photons"),
            pl.col.lost_worker_sites.filter(keep).sum().alias("restored_pixel_frames"),
            (pl.col.asic72_v2 - pl.col.asic72_v3)
            .filter(keep)
            .sum()
            .alias("restored_asic72_photons"),
            pl.col.bright_outside.filter(keep).sum().alias("bright_retained"),
            pl.col.matched_control.filter(keep)
            .sum()
            .alias("matched_controls_retained"),
        ).sort(keys).write_csv(dest / f"{name}.csv")
    attribution = pl.read_parquet(DIAG / "training-attribution.parquet").filter(
        pl.col.confirmed_event
    )
    assert len(attribution) == 8
    for sample, (total, nreject) in EXPECTED.items():
        folder = dest / sample
        folder.mkdir()
        original = CLEAN / "v2/datasets" / sample
        old = pl.read_parquet(original / "selection.parquet")
        assert len(old) == total and old.equals(
            baseline.filter(pl.col.cohort == sample).select(old.columns)
        )
        rows = old.join(excluded, on=KEYS, how="anti", maintain_order="left")
        assert (
            len(rows) == total - nreject
            and rows.join(excluded, on="frame_id", how="semi").is_empty()
        )
        rows.write_parquet(folder / "selection.parquet")
        (folder / "detector.h5").symlink_to(original / "detector.h5")
        (folder / "detector_bin1.h5").symlink_to(
            CLEAN / "v2/detectors" / sample / "detector_bin1.h5"
        )
        if sample in SAMPLES:
            shards = []
            (folder / "chunks").mkdir()
            for i in range(32):
                rel = Path("chunks") / f"chunk_{i:03d}.parquet"
                ids = pl.read_parquet(BASE / sample / rel)
                kept = ids.join(
                    excluded, on="frame_id", how="anti", maintain_order="left"
                )
                if sample == "bp20" and i == 30:
                    assert len(ids) == 2939 and len(kept) == 2931
                    assert attribution.join(ids, on="frame_id", how="anti").is_empty()
                kept.write_parquet(folder / rel)
                shards.append(kept)
            assert pl.concat(shards)["frame_id"].equals(rows["frame_id"])
    checks = {
        str(p.relative_to(dest)): digest(p) for p in dest.rglob("*") if p.is_file()
    }
    (dest / "inputs.json").write_text(
        json.dumps({"sources": pins, "products": checks}, indent=2)
    )


def main():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    pins = inputs()
    with TemporaryDirectory(dir=ROOT.parent, prefix=".reject388-") as scratch:
        dest = Path(scratch) / ROOT.name
        dest.mkdir()
        build(dest, pins)
        dest.rename(ROOT)


if __name__ == "__main__":
    main()
