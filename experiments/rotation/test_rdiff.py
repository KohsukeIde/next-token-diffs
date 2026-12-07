"""CPU-only synthetic acceptance checks; run with /usr/bin/python3 test_rdiff.py."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from rdiff_write import top_basis, write_rdiff, selected_sequences, same_tokenizer
from rdiff_apply import Moments, token_weights


class RdiffTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(73)

    def test_planted_basis(self):
        U, _ = np.linalg.qr(self.rng.normal(size=(9, 2)))
        coeff = self.rng.normal(size=(300, 2)) * [3., 1.]
        delta = coeff @ U.T
        basis, eig, shares = top_basis(delta.T @ delta, 2)
        np.testing.assert_allclose(basis @ basis.T, U @ U.T, atol=1e-12)
        self.assertAlmostEqual(eig.sum() / np.square(delta).sum(), 1.)
        self.assertAlmostEqual(shares['4'], 1.)
        self.assertLess(shares['1'], 1.)
        np.testing.assert_allclose(delta @ basis @ basis.T, delta, atol=1e-12)

    def test_sequential_pairs(self):
        # y1=A1*a; y2=P*y1+A2*a. Pair 2 must remove the change P*DeltaA1*a.
        a0 = self.rng.normal(size=(240, 5))
        a = torch.tensor(np.concatenate([a0, -a0]), dtype=torch.float64)
        B = torch.eye(2, dtype=torch.float64)
        P = torch.tensor([[.4, .2], [-.1, .7]], dtype=torch.float64)
        C1 = torch.tensor(self.rng.normal(size=(2, 5)))
        C2 = torch.tensor(self.rng.normal(size=(2, 5)))
        A1 = torch.tensor(self.rng.normal(size=(2, 5)))
        A2 = torch.tensor(self.rng.normal(size=(2, 5)))
        k = 1.7
        target1, target2 = a @ C1.T, a @ C2.T
        base1 = a @ A1.T
        base2 = base1 @ P.T + a @ A2.T
        first = Moments(5, 2)
        first.add(a, target1)
        solved1, intercept, _ = first.solve(0.)
        np.testing.assert_allclose(intercept.numpy(), 0., atol=1e-12)
        edit1 = a @ (A1 + k * B @ solved1).T
        now2 = edit1 @ P.T + a @ A2.T
        missing2 = target2 - (now2 - base2) @ B / k
        self.assertGreater(float((missing2 - target2).norm()), 1.)
        second = Moments(5, 2)
        second.add(a[:240], missing2[:240])
        second.add(a[240:], missing2[240:])
        solved2, intercept2, _ = second.solve(0.)
        np.testing.assert_allclose(solved2.numpy(), (C2-P@C1).numpy(), atol=1e-12)
        edit2 = edit1 @ P.T + a @ (A2 + k * B @ solved2).T
        np.testing.assert_allclose(((edit1-base1)@B/k).numpy(), target1.numpy(), atol=1e-12)
        np.testing.assert_allclose(((edit2-base2)@B/k).numpy(), target2.numpy(), atol=1e-12)
        self.assertAlmostEqual(second.r2(solved2, intercept2), 1.)

    def test_norm_weighted_moments(self):
        a = torch.tensor(self.rng.normal(size=(80, 4)))
        g = torch.tensor(self.rng.normal(size=(80, 3)) + 2.)
        eps = float(g.norm(dim=1).mean())
        w = token_weights(g, 'norm', eps)
        np.testing.assert_allclose(w.numpy(), eps + np.linalg.norm(g.numpy(), axis=1))
        m = Moments(4, 3)
        m.add(a[:29], g[:29], w[:29]); m.add(a[29:], g[29:], w[29:])
        ac = a - (w[:, None]*a).sum(0)/w.sum()
        gc = g - (w[:, None]*g).sum(0)/w.sum()
        H, Z = ac.T @ (w[:, None]*ac), gc.T @ (w[:, None]*ac)
        lam = .17
        expected = torch.linalg.solve(H + lam*H.trace()/4*torch.eye(4), Z.T).T
        C, intercept, _ = m.solve(lam)
        np.testing.assert_allclose(C.numpy(), expected.numpy(), atol=1e-12)
        expected_i = (w[:, None]*(g-a@C.T)).sum(0)/w.sum()
        np.testing.assert_allclose(intercept.numpy(), expected_i.numpy(), atol=1e-12)
        wrong = torch.linalg.solve(ac.T@ac + lam*(ac.T@ac).trace()/4*torch.eye(4), Z.T).T
        self.assertGreater(float((C-wrong).norm()), .1)
        explicit = 1 - float((w[:, None]*(g-a@C.T-intercept).square()).sum() /
                             (w[:, None]*gc.square()).sum())
        self.assertAlmostEqual(m.r2(C, intercept), explicit)
        with self.assertRaises(AssertionError):
            token_weights(torch.zeros(3, 2), 'norm', 0.)

    def test_writer_contract(self):
        layers, offsets, indices = [3, 7], np.array([0, 3, 8]), np.array([0, 1])
        bases = {l: np.linalg.qr(self.rng.normal(size=(6, 2)))[0] for l in layers}
        eig = {l: np.array([4., 1.]) for l in layers}
        gamma = {l: self.rng.normal(size=(8, 2)) for l in layers}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'manifest.json').write_text('{}')
            path = folder / 'rdiff.npz'
            write_rdiff(path, layers, bases, eig, gamma, offsets, indices)
            with np.load(path) as z:
                self.assertEqual(set(z.files), {'layers', 'offset', 'seq_index',
                    'U_3', 'eig_3', 'gamma_3', 'U_7', 'eig_7', 'gamma_7'})
                self.assertEqual(z['offset'].dtype, np.int64)
                self.assertEqual(z['seq_index'].dtype, np.int64)
                for l in layers:
                    self.assertEqual(z[f'U_{l}'].shape, (6, 2))
                    self.assertEqual(z[f'eig_{l}'].shape, (2,))
                    self.assertEqual(z[f'gamma_{l}'].shape, (8, 2))
                    self.assertEqual(z[f'gamma_{l}'].dtype, np.float16)
                    np.testing.assert_array_equal(z[f'gamma_{l}'], gamma[l].astype(np.float16))
            with self.assertRaises(AssertionError):
                write_rdiff(path, layers, bases, eig, gamma, offsets, indices)
            self.assertTrue((folder / 'manifest.json').exists())

    def test_sequence_cap_and_tokenizer(self):
        seqs = [(list(range(n)), 1, i) for i, n in enumerate([4, 3, 5])]
        ix, off = selected_sequences(seqs, 6)
        np.testing.assert_array_equal(ix, [0, 1])
        np.testing.assert_array_equal(off, [0, 4, 6])
        np.testing.assert_array_equal(selected_sequences(seqs, None)[1], [0, 4, 7, 12])
        with tempfile.TemporaryDirectory() as tmp:
            b, e = Path(tmp)/'base', Path(tmp)/'edit'
            b.mkdir(); e.mkdir()
            same_tokenizer(b, e, 3, 3)
            with self.assertRaises(AssertionError):
                same_tokenizer(b, e, 3, 4)
            (b/'tokenizer.json').write_text('{}')
            (e/'tokenizer.json').write_text('{ }')
            with self.assertRaises(AssertionError):
                same_tokenizer(b, e, 3, 3)



class LinearFit(unittest.TestCase):
    def test_weight_only_least_squares(self):
        # activations 1, 2 and targets 2, 3: with an intercept the slope is 1 (intercept 1); the weight-only least
        # squares is 8/5. The affine fit's weights alone leave a squared error of 2, the linear fit 0.2.
        m = Moments(1, 1)
        m.add(torch.tensor([[1.], [2.]]), torch.tensor([[2.], [3.]]))
        C, b, _ = m.solve(0.)
        self.assertAlmostEqual(float(C), 1., places=9); self.assertAlmostEqual(float(b), 1., places=9)
        C2, b2, _ = m.solve(0., center=False)
        self.assertAlmostEqual(float(C2), 1.6, places=9); self.assertEqual(float(b2), 0.)
        err = lambda c: (c * 1 - 2) ** 2 + (c * 2 - 3) ** 2
        self.assertAlmostEqual(err(float(C)), 2., places=9); self.assertAlmostEqual(err(float(C2)), 0.2, places=9)

    def test_linear_fit_is_optimal_among_weights(self):
        g = torch.Generator().manual_seed(0)
        a = torch.randn(200, 6, generator=g, dtype=torch.float64) + 2.   # activations with a mean, as after a gate
        t = a @ torch.randn(6, 3, generator=g, dtype=torch.float64) + torch.randn(3, generator=g, dtype=torch.float64)
        m = Moments(6, 3)
        m.add(a, t)
        Ca, _, _ = m.solve(0.)
        Cl, _, _ = m.solve(0., center=False)
        ea, el = float((a @ Ca.T - t).square().sum()), float((a @ Cl.T - t).square().sum())
        ref = torch.linalg.lstsq(a, t).solution.T
        self.assertTrue(torch.allclose(Cl, ref, atol=1e-8)); self.assertLess(el, ea)

    def test_the_two_fits_differ_by_one_rank_one_term(self):
        # 2026-12-08: for the same moments and ridge, C_linear = C_affine + b m^T, with b the affine fit's intercept and
        # m = (H + ridge I)^-1 s_a (named by an external code review). `--fit rank1` writes that term alone.
        g = torch.Generator().manual_seed(1)
        a = torch.randn(300, 6, generator=g, dtype=torch.float64) + 1.5
        t = a @ torch.randn(6, 3, generator=g, dtype=torch.float64) + torch.randn(3, generator=g, dtype=torch.float64)
        w = torch.rand(300, generator=g, dtype=torch.float64) + 0.5
        for lam, weights in ((0., None), (0.1, None), (0.1, w)):
            m = Moments(6, 3)
            m.add(a, t, weights)
            term, b, vec, Ca, Cl, _ = m.rank_one_term(lam)
            self.assertTrue(torch.allclose(term, torch.outer(b, vec), atol=1e-9))
            self.assertTrue(torch.allclose(Ca + term, Cl, atol=1e-12))
            self.assertEqual(int(torch.linalg.matrix_rank(term, tol=1e-8)), 1)


if __name__ == '__main__':
    unittest.main()
