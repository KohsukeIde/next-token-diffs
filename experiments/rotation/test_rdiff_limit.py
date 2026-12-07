"""CPU-only synthetic checks; run with /usr/bin/python3 test_rdiff_limit.py."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from rdiff_limit import (center_slots, slot_weights, NormalEquations, constraint_matrix,
                         solve_calibration, intervention, write_results, RESULT_KEYS, BASIS_KEYS)
from rdiff_apply_b import dual_coefficients, load_bases


class LimitTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(72)

    def test_centering_weights(self):
        lp = self.rng.normal(size=(5, 4))
        d = self.rng.normal(size=(5, 4))
        valid = np.ones((5, 4), dtype=bool)
        valid[1, 2:] = False
        valid[2] = False
        w = slot_weights(lp, d, valid)
        np.testing.assert_allclose(w.sum(1), [1, 1, 0, 1, 1])
        self.assertTrue(np.all(w[~valid] == 0))
        shift = self.rng.normal(size=(5, 1))
        np.testing.assert_allclose(w, slot_weights(lp + shift, d + shift, valid), atol=1e-15)
        dc = center_slots(d, w)
        np.testing.assert_allclose(dc, center_slots(d + shift, w), atol=1e-15)
        changed = d.copy(); changed[~valid] = np.nan
        np.testing.assert_allclose(dc, center_slots(changed, w))
        np.testing.assert_allclose(w, slot_weights(lp, changed, valid))
        x = self.rng.normal(size=(5, 4, 3))
        xc = center_slots(x, w)
        np.testing.assert_allclose((xc * w[:, :, None]).sum(1), 0, atol=1e-15)
        np.testing.assert_allclose(xc, center_slots(x + shift[:, :, None], w), atol=1e-15)

    def test_streamed_constraints(self):
        p, r, m = 2, 2, 3
        size = p*r*m
        x = self.rng.normal(size=(30, 5, size))
        y = self.rng.normal(size=(30, 5))
        w = slot_weights(self.rng.normal(size=y.shape), y, np.ones_like(y, dtype=bool))
        x, y = center_slots(x, w), center_slots(y, w)
        stats = NormalEquations(size)
        for start, stop in ((0, 7), (7, 20), (20, 30)):
            stats.add(x[start:stop], y[start:stop], w[start:stop])
        X = x.reshape(-1, size) * np.sqrt(w.ravel())[:, None]
        Y = y.ravel() * np.sqrt(w.ravel())
        np.testing.assert_allclose(stats.G, X.T @ X, atol=1e-13)
        np.testing.assert_allclose(stats.b, X.T @ Y, atol=1e-13)
        solutions = solve_calibration(stats, p, r, m, 0.)
        np.testing.assert_array_equal(solutions['identity'], np.tile(np.eye(r, m)[None], (p, 1, 1)))
        for kind in ('full', 'diag', 'scale'):
            # Explicit brute-force design columns, independent of constraint_matrix.
            columns = []
            if kind == 'full':
                columns = [X[:, j] for j in range(size)]
            elif kind == 'diag':
                columns = [X[:, (i*r+j)*m+j] for i in range(p) for j in range(r)]
            else:
                columns = [sum(X[:, (i*r+j)*m+j] for j in range(r)) for i in range(p)]
            design = np.stack(columns, axis=1)
            fitted = np.linalg.lstsq(design, Y, rcond=None)[0]
            A = solutions[kind].ravel()
            np.testing.assert_allclose(X @ A, design @ fitted, atol=1e-13)
            np.testing.assert_allclose(stats.explained(A), 1 - np.linalg.norm(Y-X@A)**2/(Y@Y), atol=1e-14)
            T = constraint_matrix(kind, p, r, m)
            np.testing.assert_allclose(X @ T, design)
        ridge = .07
        fitted = solve_calibration(stats, p, r, m, ridge)
        for kind in ('full', 'diag', 'scale'):
            T = constraint_matrix(kind, p, r, m)
            design = X @ T
            # 2026-12-03: one ridge for all three, set on the full problem (ridge * trace(X^T X) / size on |T c|^2)
            lam = ridge * np.trace(X.T @ X) / X.shape[1]
            direct = np.linalg.lstsq(np.vstack([design, np.sqrt(lam)*T]),
                                     np.r_[Y, np.zeros(T.shape[0])], rcond=None)[0]
            np.testing.assert_allclose(fitted[kind].ravel(), T @ direct, atol=1e-11)

    def test_linear_world(self):
        # Column-state convention: y=kQx, Wt kQ P=Ws. Each candidate response
        # is gamma_j times Wt W_c; slot centring removes the softmax normalizer.
        n, d, vocab = 90, 2, 5
        x = self.rng.normal(size=(n, d))
        Q = np.linalg.qr(self.rng.normal(size=(d, d)))[0]
        k = 1.8
        Ws = self.rng.normal(size=(vocab, d))
        W = k * Q
        gamma = x.copy()
        def logsoftmax(z):
            z = z - z.max(1, keepdims=True)
            return z - np.log(np.exp(z).sum(1, keepdims=True))
        for P in (np.eye(d), np.array([[1.4, .6], [-.3, .8]])):
            Wt = Ws @ np.linalg.inv(W @ P)
            np.testing.assert_allclose(Wt @ W @ P, Ws, atol=1e-14)
            y = x @ W.T
            lp = logsoftmax(y @ Wt.T)
            target_logits = gamma @ Ws.T
            delta = logsoftmax(y @ Wt.T + target_logits) - lp
            w = slot_weights(lp, delta, np.ones_like(lp, dtype=bool))
            responses = []
            for j in range(d):
                for c in range(d):
                    v = gamma[:, j, None] * W[:, c][None]
                    responses.append(logsoftmax((y + v) @ Wt.T) - lp)
            response = center_slots(np.stack(responses, axis=-1), w)
            target = center_slots(delta, w)
            stats = NormalEquations(d*d)
            stats.add(response, target, w)
            A = solve_calibration(stats, 1, d, d, 0.)
            np.testing.assert_allclose(A['full'][0], P.T, atol=1e-12)
            self.assertAlmostEqual(stats.explained(A['full']), 1., places=12)
            if np.array_equal(P, np.eye(d)):
                self.assertAlmostEqual(stats.explained(A['identity']), 1., places=12)
            else:
                self.assertLess(stats.explained(A['identity']), .99)

    def test_clamp_add(self):
        base, vector = self.rng.normal(size=(2, 4, 7)), self.rng.normal(size=(2, 4, 7))
        # A single hook sees the unedited layer output, exactly its cached baseline.
        np.testing.assert_array_equal(intervention(base, base, vector, 'add'),
                                      intervention(base, base, vector, 'clamp'))
        current = base + 3.
        np.testing.assert_allclose(intervention(current, base, vector, 'add') -
                                   intervention(current, base, vector, 'clamp'), 3.)

    def test_dual_basis(self):
        unit = np.linalg.qr(self.rng.normal(size=(8, 3)))[0]
        k = 2.7
        B = k * unit
        change = self.rng.normal(size=(20, 8))
        coef = dual_coefficients(change, B)
        np.testing.assert_allclose(coef, change @ B / k**2, atol=1e-14)
        np.testing.assert_allclose(coef, change @ unit / k, atol=1e-14)
        C = self.rng.normal(size=(3, 11))
        np.testing.assert_allclose(B @ C, k * unit @ C, atol=1e-14)
        B = self.rng.normal(size=(8, 3))
        c = self.rng.normal(size=(20, 3))
        np.testing.assert_allclose(dual_coefficients(c @ B.T, B), c, atol=1e-14)
        with self.assertRaises(AssertionError):
            dual_coefficients(change, np.zeros((8, 3)))

    def test_output_contract(self):
        pairs = [(1, 3), (2, 5)]
        bases = {f'{key}_{s}_{t}': self.rng.normal(size=(7, 2)) for key in BASIS_KEYS for s, t in pairs}
        result = dict(args={}, sha256={}, pairs={}, levels=[], solutions={}, geometry={},
                      partition={}, calibration_partition={}, pass_count={}, seconds=0.)
        self.assertEqual(set(result), RESULT_KEYS)
        with tempfile.TemporaryDirectory() as directory:
            # job_py.sh already created these; they must not prevent result creation.
            (Path(directory) / 'manifest.json').write_text('{}')
            (Path(directory) / 'job.log').write_text('started')
            write_results(directory, result, bases, pairs)
            with np.load(Path(directory) / 'basis.npz') as z:
                self.assertEqual(set(z.files), set(bases) | {'pairs'})
                self.assertEqual(z['pairs'].dtype, np.int64)
                np.testing.assert_array_equal(z['pairs'], pairs)
                for name in bases:
                    self.assertEqual(z[name].dtype, np.float32)
                    self.assertEqual(z[name].shape, (7, 2))
            for key in BASIS_KEYS:
                loaded = load_bases(Path(directory) / 'basis.npz', pairs, 2, key)
                for s, t in pairs:
                    np.testing.assert_array_equal(loaded[s, t], bases[f'{key}_{s}_{t}'].astype(np.float32))
            self.assertEqual(set(json.loads((Path(directory) / 'limit.json').read_text())), RESULT_KEYS)
            with self.assertRaises(AssertionError):
                write_results(directory, result, bases, pairs)
            (Path(directory) / 'limit.json').unlink()
            with self.assertRaises(AssertionError):
                write_results(directory, result, bases, pairs)
            (Path(directory) / 'basis.npz').unlink()
            (Path(directory) / 'limit.json').write_text('{}')
            with self.assertRaises(AssertionError):
                write_results(directory, result, bases, pairs)


if __name__ == '__main__':
    unittest.main()
