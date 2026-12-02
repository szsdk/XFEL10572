"""Numerical and provenance checks. Run with the project Python from checkout root."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from xfel10572.pr3d.emc import Config, Engine, Measurements, contract, resume, save
from xfel10572.pr3d.emc.checkpoint import digest_file
from xfel10572.pr3d.emc.model import quadrature
from xfel10572.pr3d.emc.runner import ROOT


class Invariants(unittest.TestCase):
    def setUp(self):
        self.c = Config(size=9, voxel_size=1, seed=7, beta=(1, 1),
                        rotations=(1, 1), fit_fluence_from=2, friedel=False)
        # One known orientation and voxel-centered hits admit an analytic M step.
        q = quadrature(self.c, 1).inv().apply(np.array([[1., 0, 0], [0, 2., 0]]))
        self.d = Measurements(sparse.csr_matrix([[2, 8], [4, 12]]), np.array([4, 2]),
                              np.array([17, 9]), q, np.array([2., 4.]), np.zeros(2))

    def test_count_exposure_and_axis_order(self):
        engine = Engine(self.d, self.c)
        fitted, _ = engine.step(engine.initial())
        np.testing.assert_allclose([fitted.intensity[5, 4, 4], fitted.intensity[4, 6, 4]],
                                   [3/2, 10/4])
        np.testing.assert_allclose([fitted.coverage[5, 4, 4], fitted.coverage[4, 6, 4]], [4, 8])
        # Counts, exposure and coordinates permuted jointly give the same grid.
        perm = [1, 0]
        counts = self.d.counts[:, perm].sorted_indices()
        d2 = replace(self.d, counts=counts, pixel_id=self.d.pixel_id[perm],
                     q=self.d.q[perm], exposure=self.d.exposure[perm])
        other = Engine(d2, self.c)
        np.testing.assert_allclose(fitted.intensity, other.step(other.initial())[0].intensity)

    def test_fixed_background_and_fluence_gauge(self):
        engine = Engine(replace(self.d, background=np.array([0.3, 0.6])),
                        replace(self.c, fit_fluence_from=0))
        old = engine.initial()
        new, _ = engine.step(old)
        np.testing.assert_allclose(new.fluence, np.array([10, 16])/13)
        # With one orientation and normalized fluences, exact signal/background split.
        old_signal = old.intensity[5, 4, 4]
        self.assertAlmostEqual(new.intensity[5, 4, 4], 1.5*old_signal/(old_signal+0.3))

    def test_direct_and_pooled_coverage(self):
        engine = Engine(self.d, replace(self.c, friedel=True))
        state, _ = engine.step(engine.initial())
        self.assertGreater(state.direct_coverage[5,4,4], 0)
        self.assertEqual(state.direct_coverage[3,4,4], 0)
        np.testing.assert_array_equal(state.coverage, (state.direct_coverage +
                                                       state.direct_coverage[::-1,::-1,::-1])/2)
        np.testing.assert_array_equal(state.intensity, state.intensity[::-1,::-1,::-1])

    def test_nested_orientations(self):
        small = quadrature(self.c, 7).as_matrix()
        large = quadrature(self.c, 31).as_matrix()
        np.testing.assert_array_equal(small, large[:7])
        np.testing.assert_allclose(np.linalg.det(large), 1)

    def test_invalid_inputs(self):
        for bad in [dict(frame_id=np.array([2, 2])), dict(pixel_id=np.array([17, 17])),
                    dict(counts=sparse.csr_matrix([[0, 0], [0, 1]])),
                    dict(counts=sparse.csr_matrix([[0, 0.5], [0, 1]])),
                    dict(exposure=np.array([2, 0])), dict(background=np.array([0, np.nan]))]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(self.d, **bad)
        with self.assertRaisesRegex(ValueError, "exhausts"):
            Engine(replace(self.d, background=np.ones(2)*10), self.c).initial()
        with self.assertRaisesRegex(ValueError, "Grid"):
            Engine(self.d, replace(self.c, size=3))

    def test_restart_guards(self):
        e = Engine(self.d, self.c)
        binding = contract(e, {"kind":"synthetic invariant"}, "uv.lock")
        ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            p = Path(folder)/"step.h5"
            state, _ = e.step(e.initial())
            checksum = save(p, state, binding)
            with self.assertRaises(FileExistsError):
                save(p, state, binding)
            swapped = Engine(replace(self.d, frame_id=self.d.frame_id[::-1]), self.c)
            bad = contract(swapped, {"kind":"synthetic invariant"}, "uv.lock")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                resume(p, swapped, bad, sha256=checksum)
            resumed = resume(p, e, binding, sha256=checksum)
            np.testing.assert_array_equal(e.step(resumed)[0].intensity, e.step(state)[0].intensity)
            with h5py.File(p, "r+") as h:
                h["intensity"][0,0,0] += 1
            for digest in (checksum, digest_file(p)):
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    resume(p, e, binding, sha256=digest)


if __name__ == "__main__":
    unittest.main()
