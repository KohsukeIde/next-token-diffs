"""CPU-only checks of ckpt_delta.py; run with /usr/bin/python3 test_ckpt_delta.py."""
import os
import tempfile
import unittest

import torch
from safetensors.torch import load_file, save_file

from ckpt_delta import build

L1, L2, EMB = 'layers.1.down_proj.weight', 'layers.2.down_proj.weight', 'embed.weight'


def save(folder, tensors, files=()):
    os.makedirs(folder)
    save_file(tensors, os.path.join(folder, 'model.safetensors'), metadata={'format': 'pt'})
    for name, text in files:
        with open(os.path.join(folder, name), 'w') as f:
            f.write(text)


class CkptDeltaTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(5)
        r = lambda *shape: torch.randn(*shape, generator=g)
        self.base = {L1: r(6, 4), L2: r(6, 4), EMB: r(9, 3)}
        self.a, self.b = dict(self.base), dict(self.base)
        self.a[L1] = self.base[L1] + 0.1 * r(6, 4)
        self.b[L1] = self.a[L1] + torch.outer(r(6), r(4))      # layer 1: the two writes differ by a rank-one term
        self.a[L2] = self.base[L2] + 0.1 * r(6, 4)
        self.b[L2] = self.a[L2] + 0.05 * r(6, 4)                # layer 2: by a full-rank matrix
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = lambda name: os.path.join(self.tmp.name, name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_three(self, cast=None):
        for name, tensors in (('base', self.base), ('a', self.a), ('b', self.b)):
            save(self.dir(name), {k: (v.to(cast) if cast else v) for k, v in tensors.items()},
                 files=(('config.json', '{"model": "tiny"}'),) if name == 'base' else ())

    def test_base_plus_difference(self):
        self.write_three()
        stats = build(self.dir('base'), self.dir('a'), self.dir('b'), self.dir('out'), device='cpu')
        out = load_file(os.path.join(self.dir('out'), 'model.safetensors'))
        self.assertEqual(sorted(out), sorted(self.base))
        for k in (L1, L2):
            self.assertTrue(torch.allclose(out[k], self.base[k] + (self.b[k] - self.a[k]), atol=1e-6))
            # the first version plus the difference is the second write
            self.assertTrue(torch.allclose(self.a[k] + (out[k] - self.base[k]), self.b[k], atol=1e-5))
        self.assertTrue(torch.equal(out[EMB], self.base[EMB]))
        self.assertTrue(os.path.isfile(os.path.join(self.dir('out'), 'config.json')))
        self.assertEqual(stats['changed_tensors'], 2)
        self.assertEqual(sorted(stats['tensors']), [L1, L2])
        self.assertGreater(stats['tensors'][L1]['top_singular_energy_share'], 1 - 1e-6)
        self.assertLess(stats['tensors'][L2]['top_singular_energy_share'], 0.99)
        for k in (L1, L2):
            self.assertAlmostEqual(stats['tensors'][k]['fro_difference'], float((self.b[k] - self.a[k]).norm()), places=5)
            self.assertAlmostEqual(stats['tensors'][k]['fro_a_change'], float((self.a[k] - self.base[k]).norm()), places=5)
            self.assertLess(stats['tensors'][k]['stored_relative_error'], 1e-5)
            # the rank statistics against the eigenvalues of D D^T, and the cosine, both computed here in 64-bit floats
            D, DA = (self.b[k] - self.a[k]).double(), (self.a[k] - self.base[k]).double()
            eig = torch.linalg.eigvalsh(D @ D.T).flip(0)
            self.assertAlmostEqual(stats['tensors'][k]['top_singular_energy_share'], float(eig[0] / eig.sum()), places=6)
            self.assertAlmostEqual(stats['tensors'][k]['top2_singular_energy_share'], float(eig[:2].sum() / eig.sum()), places=6)
            self.assertAlmostEqual(stats['tensors'][k]['cosine_with_a_change'], float((D * DA).sum() / (D.norm() * DA.norm())), places=6)
        s = stats['summary']
        self.assertAlmostEqual(s['norm_ratio_difference_to_a_change_max'],
                               max(float((self.b[k] - self.a[k]).norm() / (self.a[k] - self.base[k]).norm()) for k in (L1, L2)), places=5)
        self.assertEqual(s['elements'], 48)

    def test_stats_only_writes_nothing(self):
        self.write_three()
        stats = build(self.dir('base'), self.dir('a'), self.dir('b'), None, device='cpu')
        self.assertEqual(stats['changed_tensors'], 2)
        self.assertFalse(os.path.exists(self.dir('out')))

    def test_sixteen_bit_checkpoints_keep_their_type_and_record_the_rounding(self):
        self.write_three(cast=torch.bfloat16)
        stats = build(self.dir('base'), self.dir('a'), self.dir('b'), self.dir('out'), device='cpu')
        out = load_file(os.path.join(self.dir('out'), 'model.safetensors'))
        self.assertTrue(all(v.dtype == torch.bfloat16 for v in out.values()))
        differing = 0
        for k in (L1, L2):
            x, ya, yb = (t[k].to(torch.bfloat16) for t in (self.base, self.a, self.b))
            # the stored values: the sum in 32-bit floats, cast back
            self.assertTrue(torch.equal(out[k], (x.float() + (yb.float() - ya.float())).to(torch.bfloat16)))
            # the recorded error against the sum in 64-bit floats, computed here
            D = yb.double() - ya.double()
            error = float(((out[k].double() - x.double()) - D).norm() / D.norm())
            self.assertGreater(error, 0.)                                           # the cast back rounds
            self.assertAlmostEqual(stats['tensors'][k]['stored_relative_error'], error, places=12)
            self.assertEqual(stats['tensors'][k]['float32_difference_relative_error'], 0.)
            n = int((out[k] != (x.double() + D).to(torch.bfloat16)).sum())
            self.assertEqual(stats['tensors'][k]['elements_differing_from_the_64bit_sum'], n)
            differing += n
        self.assertEqual(stats['summary']['elements_differing_from_the_64bit_sum'], differing)
        self.assertTrue(torch.equal(out[EMB], self.base[EMB].to(torch.bfloat16)))

    def test_a_difference_that_32_bits_cannot_hold_is_reported(self):
        # base = A = 1 and B = 2^-30 in one element: in 32-bit floats D rounds to -1 and the stored value to 0, where
        # the exact sum is 2^-30. The record must say so (named by a code review, 2026-12-08).
        tiny = 2.0 ** -30
        base = {'bias': torch.tensor([1.0, 0.5], dtype=torch.bfloat16)}
        a = {'bias': torch.tensor([1.0, 0.75], dtype=torch.bfloat16)}
        b = {'bias': torch.tensor([tiny, 0.75], dtype=torch.bfloat16)}
        for name, tensors in (('base', base), ('a', a), ('b', b)):
            save(self.dir(name), tensors)
        stats = build(self.dir('base'), self.dir('a'), self.dir('b'), self.dir('out'), device='cpu')
        out = load_file(os.path.join(self.dir('out'), 'model.safetensors'))
        self.assertEqual(out['bias'].tolist(), [0.0, 0.5])
        rec = stats['tensors']['bias']
        self.assertEqual(rec['elements_differing_from_the_64bit_sum'], 1)
        self.assertAlmostEqual(rec['float32_difference_relative_error'] / tiny, 1., places=6)
        self.assertAlmostEqual(rec['stored_relative_error'] / tiny, 1., places=6)
        self.assertNotIn('top_singular_energy_share', rec)                          # rank statistics are for matrices
        self.assertAlmostEqual(rec['cosine_with_a_change'], 0., places=12)          # D and A's change touch different elements

    def test_tensors_outside_the_base_must_agree(self):
        head = torch.ones(3, 3)
        self.a['lm_head.weight'], self.b['lm_head.weight'] = head, head.clone()
        self.write_three()
        stats = build(self.dir('base'), self.dir('a'), self.dir('b'), None, device='cpu')
        self.assertEqual(stats['extra_in_edited_only'], ['lm_head.weight'])
        self.b['lm_head.weight'] = head + 1
        save(self.dir('b2'), self.b)
        with self.assertRaises(ValueError):
            build(self.dir('base'), self.dir('a'), self.dir('b2'), None, device='cpu')

    def test_identical_checkpoints_are_refused(self):
        self.write_three()
        with self.assertRaises(ValueError):
            build(self.dir('base'), self.dir('a'), self.dir('a'), None, device='cpu')


if __name__ == '__main__':
    unittest.main()
