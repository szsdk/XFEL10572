"""Exercise a matched fork and the following E-step using the CNI-155 engine."""

import argparse
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import scipy
from scipy import fft, ndimage, sparse
from scipy.special import logsumexp

from xfel10572.pr3d.emc.model import Config, Engine, Measurements, quadrature
from xfel10572.pr3d.phasing import Constraints, Coupling, assist, phase


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def samples(volume, q, matrices, spacing):
    for matrix in matrices:
        coords = matrix @ q.T / spacing + volume.shape[0] // 2
        yield ndimage.map_coordinates(volume, coords, order=1, mode="constant")


def independent_score(engine, state):
    data = engine.data
    config = engine.config
    mats = quadrature(config, config.rotations[state.iteration]).as_matrix()
    scores = []
    for signal in samples(state.intensity, data.q, mats, config.voxel_size):
        unit_rate = data.exposure * (signal + data.background)
        scores.append((data.counts @ np.log(unit_rate.clip(config.floor)))
                      - state.fluence * unit_rate.sum())
    counts = np.asarray(data.counts.sum(axis=1)).ravel()
    return float((logsumexp(scores, axis=0) - np.log(len(mats)) + counts*np.log(state.fluence)).mean())


def synthetic(config):
    rng = np.random.default_rng(20261202)
    axis = np.arange(config.size) - config.size // 2
    x, y, z = np.ix_(axis, axis, axis)
    density = 1.0 * ((x/3)**2 + (y/2)**2 + z*z <= 1)
    density += 1.4 * ((x-2)**2 + (y-1)**2 + (z-1)**2 <= 2)
    intensity = np.abs(fft.fftshift(fft.fftn(density)))**2 / 80
    a, b = np.meshgrid(np.arange(-7, 8), np.arange(-7, 8))
    r2 = a*a + b*b
    mask = (r2 >= 5) & (r2 <= 49)
    q = np.column_stack((a[mask], b[mask], 0.012*r2[mask]))
    exposure = rng.uniform(0.7, 1.6, len(q))
    background = 0.18 + 0.006*r2[mask]
    rotations = quadrature(config, 24).as_matrix()
    orientations = rng.integers(0, len(rotations), size=64)
    signal = np.stack(list(samples(intensity, q, rotations, config.voxel_size)))
    fluence = rng.uniform(0.8, 1.2, len(orientations))
    counts = rng.poisson(fluence[:, None]*exposure*(background + signal[orientations]))
    data = Measurements(sparse.csr_matrix(counts), np.arange(len(counts)), np.arange(len(q)),
                        q, exposure, background)
    return data, {"fixture_seed": 20261202}, dict(true_density=density, true_intensity=intensity,
                                                  true_orientations=orientations, true_fluence=fluence)


def measured():
    from xfel10572.pr3d.inputs import DEFAULT_RELEASE, InputRelease, verify_sha256

    verify_sha256(DEFAULT_RELEASE / "manifest.json",
                  "14da8a7b91e7c68959a9ea559515ec8f8e06649b24858aeac106208dc167dd75")
    release = InputRelease()
    source = release.open("reconstruction", "A", binning=4, radius=(40, 180))
    ordered = source.frames.sort("run", "train_id", "pulse_id")
    first = ordered.filter(ordered["run"] == ordered["run"][0])
    rows = first.unique("train_id", keep="first", maintain_order=True).head(16)
    counts, detector, frame_id = source.read(rows)
    np.testing.assert_array_equal(frame_id, rows["frame_id"].to_numpy())
    data = Measurements(sparse.csr_matrix(np.stack([counts[i] for i in range(len(rows))])),
                        frame_id, np.flatnonzero(source.pixels), detector.coor, detector.factor,
                        np.zeros(detector.num_pix))
    return data, dict(partition="reconstruction", stream="A", run=int(rows["run"][0]),
                      binning=4, annulus=[40, 180], train_ids=rows["train_id"].to_list(),
                      input_manifest_sha256=sha(release.path / "manifest.json"),
                      loader_sha256=sha(inspect.getfile(InputRelease))), {}


def run(kind, run_name, friedel):
    if Path(run_name).name != run_name or run_name in ("", ".", ".."):
        raise ValueError("choose a new run directory name")
    root = Path("assets/results/pr_assisted_3d/rebuild-v1/phasing") / run_name
    if root.exists():
        raise FileExistsError(root)
    config = Config(size=23, voxel_size=19 if kind == "measured" else 1, seed=916,
                    beta=(0.5, 0.7, 1.0), rotations=(24, 24, 24),
                    sampling="octahedral", friedel=friedel, rotation_batch=4)
    data, inputs, extra = measured() if kind == "measured" else synthetic(config)
    engine = Engine(data, config)
    constraints = Constraints(support_radius=6, raar_steps=36, er_steps=14)
    coupling = Coupling(start=2, interval=2, strength=0.25)
    first, first_log = engine.step(engine.initial())
    radius = np.sqrt(sum(a*a for a in np.ogrid[-11:12, -11:12, -11:12]))
    fill_domain = radius <= np.max(np.linalg.norm(data.q, axis=1)) / config.voxel_size
    idle, pr = assist(first, constraints=constraints, coupling=coupling, seed=613,
                      fill_domain=fill_domain, friedel_pooled=config.friedel)
    assert idle is first and pr is None
    raw, fork_log = engine.step(idle)
    coupled, result = assist(raw, constraints=constraints, coupling=coupling, seed=614,
                             fill_domain=fill_domain, friedel_pooled=config.friedel)
    np.testing.assert_array_equal(coupled.coverage, raw.coverage)
    np.testing.assert_array_equal(coupled.fluence, raw.fluence)
    np.testing.assert_array_equal(result.measured, raw.direct_coverage > 0)
    np.testing.assert_array_equal(result.coherent_next, coupled.intensity)
    if friedel:
        mate = np.s_[::-1, ::-1, ::-1]
        expected = ~result.measured & result.measured[mate]
        np.testing.assert_array_equal(result.friedel_filled, expected)
        np.testing.assert_array_equal(result.prior_filled, fill_domain & ~result.measured & ~expected)
        np.testing.assert_array_equal(coupled.intensity, coupled.intensity[mate])
        if kind == "synthetic":
            assert expected.any()
    shell = np.rint(radius[result.measured]).astype(int)
    before = np.bincount(shell, weights=raw.intensity[result.measured])
    after = np.bincount(shell, weights=coupled.intensity[result.measured])
    np.testing.assert_allclose(before, after, rtol=2e-6, atol=1e-12)
    positive = before > 0
    actual_drift = float(np.max(np.abs(after[positive]/before[positive] - 1)))
    base_final, base_log = engine.step(raw)
    pr_final, pr_log = engine.step(coupled)
    ref_ll, pr_ll = independent_score(engine, raw), independent_score(engine, coupled)
    np.testing.assert_allclose([ref_ll, pr_ll],
                               [base_log["mean_log_likelihood"], pr_log["mean_log_likelihood"]],
                               rtol=2e-8, atol=1e-8)
    assert abs(pr_ll - ref_ll) > 1e-8
    root.mkdir(parents=True, exist_ok=False)
    sparse.save_npz(root / "counts.npz", data.counts)
    np.savez_compressed(root / "pilot.npz", frame_id=data.frame_id, pixel_id=data.pixel_id,
                        direct_coverage=raw.direct_coverage, friedel_filled=result.friedel_filled,
                        q=data.q, exposure=data.exposure, background=data.background,
                        coherent_pre=raw.intensity, coverage=raw.coverage, fluence=raw.fluence,
                        coherent_next=coupled.intensity, density=result.density, support=result.support,
                        projected=result.projected, measured=result.measured, prior_filled=result.prior_filled,
                        emc_final=base_final.intensity, assisted_final=pr_final.intensity, **extra)
    report = dict(kind=kind, inputs=inputs, frames=len(data.frame_id), pixels=len(data.pixel_id),
                  photons=int(data.counts.sum()), config=asdict(config), constraints=asdict(constraints),
                  coupling=asdict(coupling), phase_seed=614, first=first_log, fork=fork_log,
                  phase=result.diagnostics, actual_shell_max_relative_drift=actual_drift, emc_next=base_log, assisted_next=pr_log,
                  independently_scored={"emc": ref_ll, "assisted": pr_ll},
                  command=sys.argv, python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  sha256={k: sha(p) for k, p in {"engine": inspect.getfile(Engine),
                          "operator": inspect.getfile(phase), "adapter": inspect.getfile(assist),
                          "driver": __file__, "uv.lock": "uv.lock"}.items()})
    (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (root / "artifacts.sha256").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(root.iterdir())))
    print(kind, report["frames"], report["pixels"], report["photons"], ref_ll, pr_ll,
          result.diagnostics["measured_relative_update"], result.diagnostics["shell_max_relative_drift"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("synthetic", "measured"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--friedel", action="store_true", help="pool mates in the EMC M-step")
    args = parser.parse_args()
    run(args.kind, args.run, args.friedel)
