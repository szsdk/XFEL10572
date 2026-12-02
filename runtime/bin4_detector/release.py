"""Audit the bp30 mask, score a bounded sample on GPU and publish the verified detector."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import emcfile as ef
import h5py
import matplotlib
import numpy as np
import polars as pl
from emcclassify.emc2d import score

from xfel10572.emc_source import BEAM, GEOMETRY, RESULTS, PatternSource

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVIDENCE = Path("assets/results/bp30_cleanup_cni143/v1")
COHORT = RESULTS / "expanded-r40-400/bp30"
DEST = Path("assets/results/bin4_detector/v1")
NAME = "det_260626_v3_bin4_bp30mask_v1.h5"
INPUT_HASHES = {
    "source_sha256.json": "23d7431e706cc9e02a13fe409ebf62dd11015f231056003a4fbb750a900d9e0d",
    "pixel_scores.parquet": "09870d884653f48b8ab4d848f85867226787e6de8cf82668394ddd38e90b5a5d",
    "dataset/detector.h5": "863450835186a0412de6527c7395ab4fbb101fc9b65db2894cca29fbeca9ecde",
    "dataset/selection.parquet": "77e06801126666bd1fe436ad7f2917e5eca172dcfbc65cd1cbb5c842241308a3",
    "validation.json": "31cc2a76c466242f69642bd6d934f07a2f34a9be78f77437c4e25c38a5966d44",
}


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_inputs():
    for name, digest in INPUT_HASHES.items():
        require(fingerprint(EVIDENCE / name) == digest, f"Changed evidence: {name}")
    inputs = json.loads((EVIDENCE / "source_sha256.json").read_text())
    for name, digest in inputs.items():
        require(fingerprint(Path(name)) == digest, f"Changed beamtime input: {name}")
    return inputs[str(GEOMETRY.resolve())]


def audit(path):
    pixels = pl.read_parquet(EVIDENCE / "pixel_scores.parquet").sort("pixel_id")
    det = ef.detector(GEOMETRY)
    radius = np.linalg.norm(det.coor, axis=1)
    original_support = (det.mask == 0) & (radius >= 40) & (radius <= 400)
    np.testing.assert_array_equal(pixels["pixel_id"], np.flatnonzero(original_support))
    np.testing.assert_array_equal(
        pixels.select("qx", "qy", "qz"), det.coor[original_support]
    )
    np.testing.assert_array_equal(
        pixels["masked"], pixels["recurring_excess"] | pixels["recurring_isolated"]
    )
    added = pixels.filter(pl.col.masked)["pixel_id"].to_numpy()
    require(
        len(added) == 278 and original_support.sum() == 19524,
        "Unexpected evidence counts",
    )
    with h5py.File(GEOMETRY) as h:
        mask = h["mask"]
        require(
            mask.dtype == np.uint8 and mask.shape == (65536,), "Unexpected native mask"
        )
        offset = mask.id.get_offset()
        require(offset is not None, "Expected contiguous mask storage")
        before = mask[:]
    np.testing.assert_array_equal(
        np.unique(before, return_counts=True)[1], [55367, 10169]
    )
    np.testing.assert_array_equal(np.unique(before), [0, 2])
    np.testing.assert_array_equal(before[added], np.zeros_like(added))
    # Compare the complete serialized files, including all HDF5 metadata and padding.
    expected = np.frombuffer(GEOMETRY.read_bytes(), dtype=np.uint8).copy()
    expected[offset + added] = ef.PixelType.BAD
    np.testing.assert_array_equal(
        np.frombuffer(path.read_bytes(), dtype=np.uint8), expected
    )
    with h5py.File(path) as h:
        after = h["mask"][:]
    np.testing.assert_array_equal(np.flatnonzero(after != before), added)
    require((after == 2).sum() == 10447, "Unexpected released mask count")
    return det, original_support, after, added


def plot(path, det, after, added):
    fig, axes = plt.subplots(1, 2, figsize=(9, 6), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.18, top=0.92, wspace=0.10)
    for ax, mask, title in zip(
        axes, [det.mask, after], ["Beamtime v3", "bp30 mask v1"]
    ):
        for value, color, label in [
            (0, "#ced6db", "Usable"),
            (2, "#455668", "Previously excluded"),
        ]:
            xy = det.coor[det.mask == value, :2]
            ax.scatter(*xy.T, s=1, c=color, linewidths=0, label=label)
        ax.set_title(f"{title} · {np.count_nonzero(mask):,} excluded")
        ax.set(xlabel="Native qx", aspect="equal")
    axes[1].scatter(
        *det.coor[added, :2].T, s=6, c="#c74313", linewidths=0, label="Newly excluded"
    )
    axes[0].set_ylabel("Native qy")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, markerscale=2.2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def check_worker(path, original, support, after):
    selection = EVIDENCE / "dataset/selection.parquet"
    rows = pl.read_parquet(
        selection,
        columns=[
            "frame_id",
            "run",
            "emc_id",
            "photons_40_400",
            "clean_photons_40_400",
            "loss_fraction",
        ],
    )
    stats = json.loads((EVIDENCE / "validation.json").read_text())
    require(rows.height == stats["retained"] == 155973, "Unexpected frame count")
    for column, key in [
        ("photons_40_400", "original_photons"),
        ("clean_photons_40_400", "clean_photons"),
    ]:
        require(
            rows[column].sum() == stats[key], f"Cohort photon total differs: {column}"
        )
    probe = pl.concat(
        [rows.sample(n=15, seed=144), rows.top_k(1, by="loss_fraction")]
    ).unique(subset="frame_id", maintain_order=True)
    ids = probe.select("frame_id")
    # Exercise both explicit selection on the original cohort and the fingerprinted pair.
    explicit = PatternSource(
        COHORT / "selection.parquet", radius=400, minimum_radius=40, detector_path=path
    )
    clean = PatternSource(selection, detector_path=path)
    photons, detector, hit_ids = explicit.read(ids)
    paired, sibling_det, paired_ids = clean.read(ids)
    keep = support & (after == 0)
    require(
        keep.sum() == stats["worker_pixels"] == 19246, "Unexpected likelihood support"
    )
    np.testing.assert_array_equal(explicit.pixels, keep)
    np.testing.assert_array_equal(clean.pixels, keep)
    np.testing.assert_array_equal(hit_ids, probe["frame_id"])
    np.testing.assert_array_equal(paired_ids, hit_ids)
    require(
        ef.detectors_allclose(
            detector, ef.project_detector_to_2d(original[keep], pixel_space="real")
        )
        and ef.detectors_allclose(sibling_det, detector),
        "Detector rows differ",
    )
    dense = photons.todense()
    np.testing.assert_array_equal(paired.todense(), dense)
    for i, (run, local) in enumerate(probe.select("run", "emc_id").iter_rows()):
        raw = ef.file_patterns(BEAM / f"emc/bin4/r{run:04d}.emc")[local]
        np.testing.assert_array_equal(raw[keep], dense[i])
        require(
            raw[support].sum() == probe["photons_40_400"][i],
            "Original annular total differs",
        )
    np.testing.assert_array_equal(dense.sum(axis=1), probe["clean_photons_40_400"])

    registry = COHORT / "model_registry/iter0003.parquet"
    model = (
        pl.scan_parquet(registry)
        .filter(pl.col.model_id == 1323)
        .select("model")
        .collect()
    )
    scores = path.parent / "probe_scores.parquet"
    score(photons, detector, hit_ids, [(1323, model["model"].to_numpy()[0])], scores)
    result = pl.read_parquet(scores).sort("hit_id")
    np.testing.assert_array_equal(result["hit_id"], np.sort(hit_ids))
    require(
        (result["model_id"] == 1323).all() and result["loglikeli"].is_finite().all(),
        "Invalid scores",
    )
    scores.unlink()
    return {
        "runs": rows["run"].unique().sort().to_list(),
        "frames": rows.height,
        "original_annular_photons": stats["original_photons"],
        "surviving_annular_photons": stats["clean_photons"],
        "score_model": 1323,
        "registry_sha256": fingerprint(registry),
        "scored_frame_ids": result["hit_id"].to_list(),
        "log_likelihood_range": [result["loglikeli"].min(), result["loglikeli"].max()],
    }


def publish(out):
    require(
        out.resolve().is_relative_to(Path("assets/results").resolve()),
        "Use project results storage",
    )
    if out.exists():
        raise FileExistsError(out)
    source_hash = verify_inputs()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        target = stage / NAME
        shutil.copyfile(EVIDENCE / "dataset/detector.h5", target)
        det, support, after, added = audit(target)
        checks = check_worker(target, det, support, after)
        plot(stage / "mask_comparison.png", det, after, added)
        manifest = {
            "detector": NAME,
            "sha256": fingerprint(target),
            "source": str(GEOMETRY.resolve()),
            "source_sha256": source_hash,
            "evidence_revision": "9d7efeabba8addcfb75b25418ab640cb1a2f1801",
            "evidence_directory": str(EVIDENCE),
            "evidence_sha256": INPUT_HASHES,
            "mask_convention": "0 usable, 2 bad; added IDs are zero-based native bin4 columns",
            "added_ids": added.tolist(),
            "bp30_validation": checks,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        shutil.copyfile(Path(__file__).with_name("README.md"), stage / "README.md")
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    publish(parser.parse_args().out)
