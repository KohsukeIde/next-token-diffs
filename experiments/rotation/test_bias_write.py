"""Local CPU tests: /usr/bin/python3 -m unittest -v test_bias_write.py."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from bias_write import (readout_fit, coefficient_fit, coefficient_metrics,
                        norm_check, log_probs, kl_sum, write_results)


class RMSNorm(torch.nn.Module):
    def __init__(self, gain, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(gain.clone())
        self.variance_epsilon = eps

    def forward(self, h):
        return self.weight * h / (h.square().mean(-1, keepdim=True)+self.variance_epsilon).sqrt()


class BiasWriteTests(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(812)

    def randn(self, *shape):
        return torch.randn(*shape, generator=self.gen, dtype=torch.float64)

    def test_readout_and_gauge(self):
        W, c0 = self.randn(80, 7), self.randn(7)
        q = self.randn(80).softmax(0)
        b = W @ c0 + 3.25
        c, report = readout_fit(W, q, b, 0., chunk=11)
        torch.testing.assert_close(c, c0, atol=1e-12, rtol=1e-12)
        self.assertAlmostEqual(report['r2'], 1., places=12)
        self.assertAlmostEqual(report['a0'], 3.25, places=12)
        for rho in (0., .03):
            c1, r1 = readout_fit(W, q, b, rho, chunk=9)
            c2, r2 = readout_fit(W, q, b+19., rho, chunk=13)
            torch.testing.assert_close(c1, c2, atol=1e-12, rtol=1e-12)
            self.assertAlmostEqual(r1['r2'], r2['r2'], places=12)

    def test_sparse_q_weighted_r2(self):
        W = self.randn(40, 3)
        q = torch.zeros(40, dtype=torch.float64)
        q[:4] = torch.tensor([.05, .15, .3, .5], dtype=torch.float64)
        b = self.randn(40)
        b[4:] *= 1000  # unobserved tokens must have no influence
        c, rep = readout_fit(W, q, b, 0., chunk=3)
        torch.testing.assert_close((W @ c+rep['a0'])[:4], b[:4], atol=1e-10, rtol=1e-10)
        self.assertAlmostEqual(rep['r2'], 1., places=12)
        c, rep = readout_fit(W, q, b, .2)
        residual = W @ c + rep['a0'] - b
        expected = 1-float(q @ residual.square()/(q @ (b-q @ b).square()))
        self.assertAlmostEqual(rep['r2'], expected, places=12)
        unweighted = 1-float(residual.square().sum()/(b-b.mean()).square().sum())
        self.assertGreater(abs(rep['r2']-unweighted), .1)

    def test_coefficient_and_outer_product(self):
        acts, w0, u = self.randn(150, 8), self.randn(8), self.randn(5)
        s = acts @ w0
        # Stream sufficient statistics in uneven batches.
        A, r = torch.zeros(8, 8, dtype=torch.float64), torch.zeros(8, dtype=torch.float64)
        for x, y in zip(acts.split(17), s.split(17)):
            A += x.T @ x
            r += x.T @ y
        w, ridge = coefficient_fit(A, r, 0.)
        self.assertEqual(ridge, 0.)
        torch.testing.assert_close(w, w0, atol=1e-12, rtol=1e-12)
        fresh = self.randn(31, 8)
        torch.testing.assert_close(fresh @ torch.outer(u, w).T, (fresh @ w0)[:, None]*u)
        met = coefficient_metrics(fresh @ w0, fresh @ w)
        self.assertAlmostEqual(met['r2_uncentred'], 1.)
        self.assertAlmostEqual(met['correlation'], 1.)
        regularized, ridge = coefficient_fit(A, r, .1)
        torch.testing.assert_close(regularized, torch.linalg.solve(A+ridge*torch.eye(8), r))
        torch.testing.assert_close(A, acts.T @ acts)  # solve must not mutate moments

    @torch.no_grad()
    def test_toy_end_to_end(self):
        n, d, vocab, width = 500, 64, 120, 6
        h = self.randn(n, d) * self.randn(n, 1).abs().add(.3)
        gain = self.randn(d).sigmoid()+.5
        norm = RMSNorm(gain)
        head = torch.nn.Linear(d, vocab, bias=False, dtype=torch.float64)
        with torch.no_grad():
            head.weight.copy_(self.randn(vocab, d)/np.sqrt(d))
        g, eps, check = norm_check(norm, h, head)
        self.assertLess(check['relative_error'], 1e-3)
        s = (h.square().mean(-1)+eps).sqrt()
        acts = self.randn(n, width)
        w0 = self.randn(width)
        acts[:, 0] = (s-acts[:, 1:] @ w0[1:])/w0[0]
        fit, held = slice(0, 300), slice(300, None)
        z = head(norm(h))
        q = z[fit].softmax(-1).mean(0)
        c0 = self.randn(d)*.001
        b = head.weight @ c0 + .02
        c, readout = readout_fit(head.weight, q, b, 0.)
        self.assertAlmostEqual(readout['r2'], 1.)
        w, _ = coefficient_fit(acts[fit].T @ acts[fit], acts[fit].T @ s[fit], 0.)
        down = torch.nn.Linear(width, d, bias=False, dtype=torch.float64)
        with torch.no_grad():
            down.weight.copy_(self.randn(d, width)*.1)
            residual = h-down(acts)
            down.weight.add_(torch.outer(c/g, w))
            new_h = residual+down(acts)
        target = log_probs(z[held]+b)
        orig = kl_sum(target, log_probs(z[held]))
        new = kl_sum(target, log_probs(head(norm(new_h[held]))))
        self.assertGreater(orig, 0)
        self.assertLess(new, .1*orig)
        with self.assertRaises(AssertionError):
            norm_check(torch.nn.LayerNorm(d).double(), h, head)
        bad = RMSNorm(torch.zeros(d))
        with self.assertRaises(AssertionError):
            norm_check(bad, h, head)
        biased = torch.nn.Linear(d, vocab, bias=True, dtype=torch.float64)
        with self.assertRaises(AssertionError):
            norm_check(norm, h, biased)

    def test_zero_centred_gain_convention(self):
        # Qwen3.5's final norm multiplies by (1 + weight); the gain must be read from the module, not from .weight
        class ZeroCentred(torch.nn.Module):
            def __init__(self, weight, eps=1e-6):
                super().__init__()
                self.weight = torch.nn.Parameter(weight.clone())
                self.eps = eps

            def forward(self, h):
                return h / (h.square().mean(-1, keepdim=True) + self.eps).sqrt() * (1.0 + self.weight)

        d, vocab = 24, 50
        h = self.randn(200, d)
        weight = self.randn(d) * .1
        head = torch.nn.Linear(d, vocab, bias=False, dtype=torch.float64)
        g, eps, check = norm_check(ZeroCentred(weight), h, head)
        self.assertEqual(check['gain_convention'], 'one_plus_weight')
        self.assertTrue(torch.allclose(g, (1 + weight).double(), atol=1e-4))
        g2, _, check2 = norm_check(RMSNorm(self.randn(d).sigmoid() + .5), h, head)
        self.assertEqual(check2['gain_convention'], 'weight')

    def test_json_schema_and_no_overwrite(self):
        data = dict(args={'alpha': 1.}, sha256={'rec': 'abc', 'bias': 'def'},
                    norm_check={'relative_error': 0.}, readout={'r2': 1.},
                    fit={'tokens': 30, 's_mean': 1., 's_std': .2},
                    held={'tokens': 10, 'kl_target_orig': .1, 'kl_target_readout': .01},
                    lambdas=[{'relative_lambda': .01, 'kl_target_new': .005,
                              'reduction': .95, 'kl_new_orig': .09,
                              'coefficient': {'r2_uncentred': 1., 'correlation': 1.},
                              'mean_logp_change': [.05]}],
                    top_tokens=[{'id': 1, 'token': 'Done', 'target_shift': .05}],
                    best_lambda=.01, build=None, seconds=1.)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/'log.txt').write_text('job log')
            result = write_results(out, **data)
            saved = json.loads((out/'bias_write.json').read_text())
            self.assertEqual(set(saved), {'args', 'sha256', 'norm_check', 'readout', 'fit',
                                         'held', 'lambdas', 'top_tokens', 'best_lambda', 'build', 'seconds'})
            self.assertEqual(saved, result)
            with self.assertRaises(FileExistsError):
                write_results(out, **data)
            self.assertEqual((out/'log.txt').read_text(), 'job log')
            self.assertEqual(json.loads((out/'bias_write.json').read_text()), saved)


if __name__ == '__main__':
    unittest.main()
