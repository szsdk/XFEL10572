"""Blind reconstruction of Poisson draws from an analytic triaxial diffraction phantom."""

from dataclasses import replace
from itertools import permutations
import numpy as np
from scipy import sparse
from scipy.special import gammaln, logsumexp
from scipy.spatial.transform import Rotation

from xfel10572.pr3d.emc import Measurements


def truth(xyz):
    x, y, z = xyz.T
    return (0.25 + 18*np.exp(-0.5*((x/1.6)**2+(y/3.5)**2+(z/6.2)**2))
            + 4*np.exp(-0.5*((abs(x)-5)**2 + (y/2)**2 + (z/3)**2)))


def generate(seed):
    rng = np.random.default_rng(seed)
    x, y = np.mgrid[-7:8, -7:8]
    keep = (x*x+y*y <= 50) & (x*x+y*y >= 2)
    # Offset curved surface tests all three coordinates.
    q = np.column_stack((x[keep], y[keep], 1+0.07*(x*x+y*y)[keep]))
    exposure = rng.uniform(0.65, 1.8, len(q))
    bg = 0.18 + 0.01*np.linalg.norm(q, axis=1)
    group = Rotation.create_group("O")
    signals = np.stack([truth(rot.apply(q)) for rot in group])
    def draw(n):
        labels = rng.integers(len(group), size=n)
        f = rng.uniform(0.65, 1.35, n)
        f /= f.mean()
        counts = rng.poisson(f[:, None] * exposure * (signals[labels] + bg))
        return counts, f
    counts, train_f = draw(480)
    validation, val_f = draw(180)
    data = Measurements(sparse.csr_matrix(counts), np.arange(len(counts)),
                        np.flatnonzero(keep), q, exposure, bg)
    return data, validation, train_f, val_f


def metrics(state, data, validation, val_f):
    # Independent interpolation implementation and fresh photons. Validation-only
    # nuisance fluences are known from the generator and fixed across comparisons.
    from scipy.ndimage import map_coordinates
    size = state.intensity.shape[0]
    cen = size//2
    rates = np.stack([data.exposure * (data.background + map_coordinates(
        state.intensity, rot.apply(data.q).T + cen, order=1))
        for rot in Rotation.create_group("O")])
    ll = (validation @ np.log(rates).T - val_f[:, None]*rates.sum(axis=1)
          + (validation.sum(axis=1)*np.log(val_f) - gammaln(validation+1).sum(axis=1))[:, None])
    coords = np.indices((size,)*3).reshape(3, -1).T - cen
    target = truth(coords).reshape((size,)*3)
    mask = state.coverage > 0
    correlations = [np.corrcoef(state.intensity[mask], target.transpose(perm)[mask])[0, 1]
                    for perm in permutations(range(3))] if mask.any() else []
    # Remove the radial mean on each shell to isolate angular recovery.
    if mask.any():
        shell = np.rint(np.linalg.norm(coords, axis=1)).astype(int).reshape(mask.shape)[mask]
        def angular(a):
            means = np.bincount(shell, a) / np.maximum(1, np.bincount(shell))
            return a - means[shell]
        angular_r = max(np.corrcoef(angular(state.intensity[mask]),
                                    angular(target.transpose(p)[mask]))[0, 1]
                        for p in permutations(range(3)))
    else:
        angular_r = None
    sampled_q = np.vstack([rot.apply(data.q) for rot in Rotation.create_group("O")])
    prediction = map_coordinates(state.intensity, sampled_q.T + cen, order=1)
    bins = np.rint(np.linalg.norm(sampled_q, axis=1)).astype(int)
    def residual(a):
        return a - (np.bincount(bins, a)/np.maximum(1, np.bincount(bins)))[bins]
    projected_angular = max(np.corrcoef(residual(prediction), residual(truth(sampled_q[:, p])))[0, 1]
                            for p in permutations(range(3)))
    return dict(sampled_angular_truth_correlation=float(projected_angular),
                heldout_log_likelihood_per_frame=float((logsumexp(ll, axis=1)-np.log(24)).mean()),
                covered_truth_correlation=float(max(correlations)) if correlations else None,
                angular_truth_correlation=angular_r)


def run_checks(engine, initial, final, validation, train_f, val_f):
    start = metrics(initial, engine.data, validation, val_f)
    end = metrics(final, engine.data, validation, val_f)
    # Score the angularly averaged final model as an isotropic null.
    q = np.indices(final.intensity.shape) - engine.config.size//2
    shell = np.rint(np.linalg.norm(q, axis=0)).astype(int)
    weights = final.coverage
    radial = np.bincount(shell.ravel(), (weights*final.intensity).ravel())
    radial /= np.maximum(1e-12, np.bincount(shell.ravel(), weights.ravel()))
    null = replace(final, intensity=np.maximum(radial[shell], 1e-12))
    null_score = metrics(null, engine.data, validation, val_f)["heldout_log_likelihood_per_frame"]
    corr_f = float(np.corrcoef(final.fluence, train_f)[0,1])
    if not (end["sampled_angular_truth_correlation"] > 0.6 and corr_f > 0.8 and
            end["heldout_log_likelihood_per_frame"] > max(start["heldout_log_likelihood_per_frame"], null_score)+10):
        raise AssertionError((start, end, null_score, corr_f))
    return dict(initial=start, final=end, radial_null_log_likelihood_per_frame=null_score,
                fluence_correlation=corr_f)


def main():
    import argparse
    import json
    from pathlib import Path
    from xfel10572.pr3d.emc import Config
    from xfel10572.pr3d.emc.checkpoint import digest_file
    from xfel10572.pr3d.emc.runner import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--fixture-seed", type=int, default=91347)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("synthetic.json"))
    args = parser.parse_args()
    d, validation, train_f, val_f = generate(args.fixture_seed)
    config = Config(**json.loads(args.config.read_text()))
    provenance = dict(kind="synthetic", fixture_seed=args.fixture_seed, validation_frames=len(val_f),
                      generator_sha256=digest_file(__file__))
    engine, initial, final, path = run(args.run, d, config, provenance)
    results = run_checks(engine, initial, final, validation, train_f, val_f)
    print(json.dumps(results, indent=2))
    (path/"recovery.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
