"""Fresh asymmetric-object experiment, including invariants and prior sensitivity."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import scipy
from scipy import fft

from xfel10572.pr3d.phasing import Constraints, Coupling, phase


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(noisy):
    # Non-centrosymmetric compact material with three different densities.
    x, y, z = np.ogrid[-15:16, -15:16, -15:16]
    truth = 1.0 * (((x+1)/3)**2 + (y/2)**2 + (z/4)**2 <= 1)
    truth += 0.75 * ((x-2)**2 + (y-1)**2 + (z+2)**2 <= 4)
    truth += 1.50 * ((x+1)**2 + (y-2)**2 + (z-3)**2 <= 3)
    true_i = np.abs(fft.fftshift(fft.fftn(truth)))**2
    radius = np.sqrt(x*x + y*y + z*z)
    background = 1.5 + 2.0 * np.exp(-radius**2 / 40)
    rng = np.random.default_rng(411)
    exposure = rng.uniform(0.06, 0.16, truth.shape)
    exposure[(radius < 2.5) | (radius > 15) | ((x == 3) & (y > -4))] = 0
    observed = background + true_i
    if noisy:
        observed = np.divide(rng.poisson(observed * exposure), exposure,
                             out=np.zeros_like(true_i), where=exposure > 0)
    return truth, true_i, background, exposure, observed, radius <= 15


def best_cosine(density, truth):
    """Translations and the diffraction twin are observationally equivalent."""
    f = fft.fftn(density)
    scores = [fft.ifftn(f * fft.fftn(t).conj()).real.max()
              for t in (truth, truth[::-1, ::-1, ::-1])]
    return float(max(scores) / (np.linalg.norm(density) * np.linalg.norm(truth)))


def check(run_dir=None):
    if run_dir:
        run_dir.mkdir(parents=True, exist_ok=False)
    base = Constraints(support_radius=8, raar_steps=150, er_steps=80)
    coupling = Coupling(start=2, interval=3, strength=0.25)
    assert [i for i in range(1, 8) if coupling.due(i)] == [2, 5]
    cases = {"base": base, "short": Constraints(support_radius=8), "inversion": replace(base, symmetry="inversion"),
             "uniform": replace(base, uniform_fraction=1),
             "fixed_support": replace(base, shrink_every=0)}
    rows = []
    for noisy in (False, True):
        truth, true_i, bg, weights, data, domain = fixture(noisy)
        if run_dir:
            np.savez_compressed(run_dir / f"fixture-noise{int(noisy)}.npz", truth=truth,
                                true_intensity=true_i, background=bg, coverage=weights,
                                intensity=data, fill_domain=domain)
        for name, config in cases.items():
            for seed in (17, 91):
                result = phase(data, weights, background=bg, constraints=config, coupling=coupling,
                               seed=seed, fill_domain=domain)
                m = weights > 0
                free = domain & ~m
                np.testing.assert_array_equal(result.measured, m)
                np.testing.assert_array_equal(result.prior_filled, free)
                assert np.all(result.coherent_next[~domain] == 0)
                assert np.all(result.density[~result.support] == 0)
                assert result.density.min() >= 0
                # Independently recompute measured shell power from total minus background.
                x, y, z = np.ogrid[-15:16, -15:16, -15:16]
                shell = np.rint(np.sqrt(x*x + y*y + z*z))[m].astype(int)
                before = np.maximum(0, data[m] - bg[m])
                np.testing.assert_allclose(np.bincount(shell, weights=result.coherent_next[m]),
                                           np.bincount(shell, weights=before), rtol=2e-6)
                np.testing.assert_allclose(result.projected, result.projected[::-1, ::-1, ::-1],
                                           atol=1e-3, rtol=1e-5)
                d = result.diagnostics
                rows.append(dict(noisy=noisy, constraint=name, seed=seed,
                                 density_cosine=best_cosine(result.density, truth),
                                 missing_relative_error=float(np.linalg.norm(result.projected[free] - true_i[free])
                                                              / np.linalg.norm(true_i[free])),
                                 **{k: v for k, v in d.items() if k != "seed"}))
                if run_dir:
                    np.savez_compressed(run_dir / f"{name}-noise{int(noisy)}-s{seed}.npz",
                                        density=result.density, support=result.support,
                                        projected=result.projected, coherent_next=result.coherent_next,
                                        measured=m, prior_filled=free)
                if name == "base" and seed == 17:
                    # Missing inputs may be arbitrary and must have no influence.
                    altered = data.copy()
                    altered[~m] = np.nan
                    repeat = phase(altered, weights, background=bg, constraints=config,
                                   coupling=replace(coupling, fill_missing=False), seed=seed)
                    np.testing.assert_array_equal(result.density, repeat.density)
                    np.testing.assert_array_equal(result.coherent_next[m], repeat.coherent_next[m])
                    assert not repeat.prior_filled.any()
    clean = [r for r in rows if not r["noisy"]]
    baseline = [r for r in clean if r["constraint"] == "base"]
    forced = [r for r in clean if r["constraint"] == "inversion"]
    assert min(r["density_cosine"] for r in baseline) > 0.8
    assert max(r["measured_amplitude_rel_error"] for r in baseline) < min(
        r["measured_amplitude_rel_error"] for r in forced)
    for r in rows:
        print(r["noisy"], r["constraint"], r["seed"],
              *(round(r[k], 4) for k in ("density_cosine", "measured_amplitude_rel_error",
                                          "missing_relative_error", "measured_relative_update")))
    if run_dir:
        metadata = dict(cases={k: asdict(v) for k, v in cases.items()}, coupling=asdict(coupling),
                        rows=rows, fixture_seed=411, command=sys.argv, python=platform.python_version(),
                        numpy=np.__version__, scipy=scipy.__version__, uv_lock_sha256=sha(Path("uv.lock")),
                        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                        sources={str(p): sha(p) for p in (Path(__file__),
                                 *Path("src/xfel10572/pr3d/phasing").glob("*.py"))})
        (run_dir / "report.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        (run_dir / "artifacts.sha256").write_text(
            "".join(f"{sha(p)}  {p.name}\n" for p in sorted(run_dir.iterdir())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="new directory name under the shared rebuild phasing root")
    run = parser.parse_args().run
    if run and (Path(run).name != run or run in (".", "..")):
        parser.error("--run must be a single new directory name")
    root = Path("assets/results/pr_assisted_3d/rebuild-v1/phasing")
    check(root / run if run else None)
