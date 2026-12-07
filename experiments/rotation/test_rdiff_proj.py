"""CPU-only synthetic checks; no model dependencies or downloads."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rdiff_proj import (RESULT_KEYS, alignment, direction_counts, energy_share,
                        pass_specs, principal_cosines, project, top_subspace,
                        write_results)


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_projection_and_chance(self):
        Q = np.linalg.qr(self.rng.normal(size=(12, 12)))[0]
        R, perpendicular = Q[:, :4], Q[:, 4:]
        v = self.rng.normal(size=(20000, 12))
        inside = project(v, R)
        outside = v-inside
        np.testing.assert_allclose(inside+outside, v, atol=1e-14)
        np.testing.assert_allclose(project(inside, R), inside, atol=1e-14)
        np.testing.assert_allclose(outside @ R, 0, atol=1e-14)
        self.assertAlmostEqual(energy_share(self.rng.normal(size=(30, 4)) @ R.T, R), 1.)
        self.assertAlmostEqual(energy_share(self.rng.normal(size=(30, 8)) @ perpendicular.T, R), 0.)
        self.assertAlmostEqual(energy_share(v, R), 4/12, delta=.005)
        self.assertAlmostEqual(float(np.mean(np.sum(inside**2, axis=1)/np.sum(v**2, axis=1))), 4/12, delta=.005)

    def test_planted_alignment(self):
        m = self.rng.normal(size=(100, 7))
        noise = self.rng.normal(size=m.shape)
        noise -= (noise*m).sum()/(m*m).sum()*m
        for a0 in (2.75, -1.25):
            delta = a0*m+noise
            result = alignment(m, delta)
            self.assertAlmostEqual(result['scalar_a'], a0)
            expected = a0*np.linalg.norm(m)/np.sqrt(a0*a0*np.sum(m*m)+np.sum(noise*noise))
            self.assertAlmostEqual(result['energy_weighted_cosine'], expected)
        with self.assertRaises(AssertionError):
            alignment(np.zeros_like(m), m)

    def test_principal_angles_from_moments(self):
        Q = np.linalg.qr(self.rng.normal(size=(12, 12)))[0]
        u, v = Q[:, :4], Q[:, 4:8]
        mix = np.linalg.qr(self.rng.normal(size=(4, 4)))[0]
        np.testing.assert_allclose(principal_cosines(u, u@mix), 1, atol=1e-14)
        np.testing.assert_allclose(principal_cosines(u, v), 0, atol=1e-14)
        x = self.rng.normal(size=(50, 4)) @ u.T
        y = self.rng.normal(size=(60, 4)) @ v.T
        U, V = top_subspace(x.T @ x, 4), top_subspace(y.T @ y, 4)
        np.testing.assert_allclose(principal_cosines(U, u), 1, atol=1e-14)
        np.testing.assert_allclose(principal_cosines(U, V), 0, atol=1e-14)
        with self.assertRaises(AssertionError):
            top_subspace(np.zeros((4,4)), 1)

    def test_energy_counts(self):
        # 2026-12-07: 21 and 9, not 20 and 10: at exactly 90% the count depends on the last bit of eigvalsh
        spectrum = np.array([40., 30., 21., 9., 0.])
        self.assertEqual(direction_counts(spectrum), {'50': 2, '90': 3})
        Q = np.linalg.qr(self.rng.normal(size=(5,5)))[0]
        data = np.diag(np.sqrt(spectrum)) @ Q.T
        self.assertEqual(direction_counts(np.linalg.eigvalsh(data.T @ data)), {'50': 2, '90': 3})
        self.assertEqual(direction_counts([5, 5]), {'50': 1, '90': 2})
        self.assertEqual(direction_counts([0, 0]), {'50': 0, '90': 0})
        with self.assertRaises(AssertionError):
            direction_counts([1, -1])

    def test_writer(self):
        expected = {'args', 'sha256', 'pairs', 'geometry', 'levels', 'partition',
                    'calibration_partition', 'pass_count', 'seconds'}
        self.assertEqual(RESULT_KEYS, expected)
        result = dict(args={'rand': 3}, sha256={'rec': 'synthetic'}, pairs={'1:2': {'scale': 2.}},
                      geometry={'1:2': {'inside_share': .5}}, levels=[{'name': 'own'}],
                      partition={'loop': [0], 'random': [2]}, calibration_partition={},
                      pass_count={'forward_calls': 10}, seconds=.25)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out/'manifest.json').write_text('{}')
            (out/'job.log').write_text('existing job log\n')
            write_results(out, result)
            self.assertEqual(json.loads((out/'proj.json').read_text()), result)
            self.assertEqual(set(json.loads((out/'proj.json').read_text())), expected)
            with self.assertRaises(FileExistsError):
                write_results(out, result)
            self.assertEqual((out/'job.log').read_text(), 'existing job log\n')
        with tempfile.TemporaryDirectory() as directory:
            result['seconds'] = float('nan')
            with self.assertRaises(ValueError):
                write_results(directory, result)
            self.assertFalse((Path(directory)/'proj.json').exists())

    def test_sweep_coverage(self):
        pairs, etas = [(11,11), (15,15)], [.5, 1., 2.]
        own = pass_specs(pairs, etas, 3, False)
        source = pass_specs(pairs, etas, 3, True)
        self.assertEqual(len(own), 2*(3*3+3)+3)
        self.assertEqual(len(source), len(own)+2*3+3)
        self.assertEqual(len(set((name, mode, eta, tuple(active)) for name,mode,eta,active in source)), len(source))
        for name,mode,eta,active in source:
            if name.startswith('own_rand'):
                self.assertEqual((mode,eta,len(active)), ('add',1.,1))
            if mode == 'clamp':
                self.assertEqual(active,pairs)
                if name != 'src_mapped':
                    self.assertEqual(eta,1.)


if __name__ == '__main__':
    unittest.main()
