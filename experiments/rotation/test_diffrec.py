"""CPU tests; only missing transformers permits a skip."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

HAS_TRANSFORMERS = importlib.util.find_spec('transformers') is not None
if HAS_TRANSFORMERS:
    from transformers import Qwen2Config, Qwen2ForCausalLM
    import diffrec as dr
    from rdiff_apply_b import BASIS_KEYS, load_bases
    from rdiff_write import selected_sequences
    from rot_proxy import target_kl
    from rot_vstar import kl_loss
    from rot_xcommon import read_diff


def cpu_collate(seqs, idx):
    n = max(len(seqs[i][0]) for i in idx)
    ids = torch.zeros(len(idx), n, dtype=torch.long)
    att = torch.zeros_like(ids)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for b, i in enumerate(idx):
        tokens, start, _ = seqs[i]
        ids[b, :len(tokens)] = torch.tensor(tokens)
        att[b, :len(tokens)] = 1
        mask[b, start-1:len(tokens)-1] = True
    return ids, att, mask, torch.full_like(ids, -100)


@unittest.skipUnless(HAS_TRANSFORMERS, 'transformers is missing')
class DiffrecTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(1)
        cfg = Qwen2Config(vocab_size=48, hidden_size=16, intermediate_size=24,
                         num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2,
                         max_position_embeddings=128, attention_dropout=0.)
        self.model = Qwen2ForCausalLM(cfg).eval().requires_grad_(False)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.seqs = [([1, 2, 3, 4, 5][:4+i%2], 2, str(i)) for i in range(12)]
        (self.path/'seqs.jsonl').write_text(''.join(json.dumps(dict(ids=s, start=st, id=i))+'\n' for s, st, i in self.seqs))
        off = np.r_[0, np.cumsum([len(s)-st for s, st, _ in self.seqs])].astype(np.int64)
        U = np.full((off[-1], 40), -1, np.int32)
        U[:, :2] = [3, 7]
        lb = np.zeros(U.shape, np.float16)
        le = lb.copy()
        lb[:, :2] = -4
        le[:, :2] = [-3, -4.5]
        np.savez(self.path/'labels.npz', ids=U, lp_b=lb, lp_e=le,
                 ctail=np.full(off[-1], .1, np.float32), offset=off)
        self.seqs, self.lab = read_diff(self.path, 48)
        self.ids, self.att, self.mask, _ = cpu_collate(self.seqs, [0, 1])
        self.U = torch.tensor(self.lab['ids'][:5], dtype=torch.long)
        self.d = torch.tensor(self.lab['d'][:5])

    def test_zero_and_exact_l0_addition(self):
        _, base = dr.activation_pass(self.model, self.ids, self.att, [1, 2, 3])
        zero = torch.zeros_like(base[1])
        _, same = dr.activation_pass(self.model, self.ids, self.att, [1, 2, 3], zero)
        for l in base:
            self.assertTrue(torch.equal(same[l]-base[l], torch.zeros_like(base[l])))
        # Binary-exact addition isolates placement from floating-point rounding.
        delta = -2*base[1]
        _, changed = dr.activation_pass(self.model, self.ids, self.att, [1, 2, 3], delta)
        self.assertTrue(torch.equal(changed[1].double()-base[1].double(), delta.double()))
        g, _, _ = dr.gradient(self.model, self.ids, self.att, self.mask, self.U, self.d, 1)
        delta = -.01*g
        _, changed = dr.activation_pass(self.model, self.ids, self.att, [1], delta)
        torch.testing.assert_close(changed[1]-base[1], delta, atol=1e-8, rtol=1e-4)

    def test_target_kl_and_gradient(self):
        g, h, loss = dr.gradient(self.model, self.ids, self.att, self.mask, self.U, self.d, 1)
        w = self.model.lm_head.weight
        expected = kl_loss(h, h, w, self.U, self.d)
        self.assertEqual(loss, float(expected))
        lp = (h @ w.T).float().log_softmax(-1)
        tilt = torch.zeros_like(lp)
        for row in range(len(lp)):
            valid = self.U[row] >= 0
            tilt[row, self.U[row, valid]] = self.d[row, valid]
        lq = (lp.double()+tilt.double()).log_softmax(-1)
        manual = (lq.exp()*(lq-lp.double().log_softmax(-1))).sum()
        torch.testing.assert_close(expected, manual, atol=1e-10, rtol=1e-6)
        torch.testing.assert_close(target_kl(lp, lp, self.U, self.d)[1].sum(), expected)
        # Check checkpointing against an ordinary suffix graph, including prompt
        # gradients caused by attention and no gradient at the final unused token.
        from contextlib import nullcontext
        with patch.object(dr, 'checkpoint_suffix', lambda *args: nullcontext()):
            direct, _, _ = dr.gradient(self.model, self.ids, self.att, self.mask, self.U, self.d, 1)
        self.assertTrue(torch.equal(g, direct))
        self.assertGreater(float(g[:, 0].abs().sum()), 0)
        self.assertEqual(float(g[0, 3:].abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def run_record(self, scales):
        out = self.path/('out'+scales)
        out.mkdir()
        (out/'manifest.json').write_text('{}')
        a = SimpleNamespace(layers='1+2+3', l0=1, scales=scales, rank=4, max_tok=16,
                            max_tokens=sum(len(s[0]) for s in self.seqs)-2, alpha=.7, out=str(out))
        with patch.object(dr, 'collate', cpu_collate):
            result = dr.run(a, self.model, self.seqs, self.lab)
        return out, a, result

    def test_record_writer_contract_and_calibration(self):
        out, a, result = self.run_record('0+0.125+0.5+1')
        cal = result['calibration']
        self.assertEqual(cal['c'], max(cal['table'], key=lambda r: r['reduction'])['c'])
        self.assertEqual(cal['sequences'], [9])
        self.assertAlmostEqual(cal['s0'], cal['kl_before']/cal['gradient_sq'])
        expected_indices, expected_offset = selected_sequences(self.seqs, a.max_tokens)
        with np.load(out/'rdiff.npz') as z:
            self.assertEqual(set(z.files), {'layers', 'seq_index', 'offset'} |
                             {f'{k}_{l}' for l in [1, 2, 3] for k in ['U', 'eig', 'gamma']})
            self.assertEqual(z['seq_index'].dtype, np.int64)
            self.assertEqual(z['offset'].dtype, np.int64)
            np.testing.assert_array_equal(z['seq_index'], expected_indices)
            np.testing.assert_array_equal(z['offset'], expected_offset)
            for key in BASIS_KEYS:
                bases = load_bases(out/'basis_self.npz', [(1, 1), (2, 2), (3, 3)], 4, key)
                for l in [1, 2, 3]:
                    U, eig, gamma = z[f'U_{l}'], z[f'eig_{l}'], z[f'gamma_{l}']
                    np.testing.assert_array_equal(bases[l, l], U.astype(np.float32))
                    np.testing.assert_allclose(U.T@U, np.eye(4), atol=1e-5)
                    self.assertEqual(gamma.shape, (expected_offset[-1], 4))
                    self.assertEqual(gamma.dtype, np.float16)
                    self.assertTrue(np.isfinite(gamma).all() and np.isfinite(U).all())
                    self.assertEqual(eig.shape, (4,))
                    self.assertTrue(np.isfinite(eig).all() and (eig >= 0).all() and (np.diff(eig) <= 0).all())
        self.assertTrue((out/'manifest.json').exists())

    def test_zero_record(self):
        out, _, _ = self.run_record('0')
        with np.load(out/'rdiff.npz') as z:
            for l in z['layers']:
                self.assertFalse(z[f'gamma_{l}'].any())
                self.assertFalse(z[f'eig_{l}'].any())

    def test_bfloat16_and_multiple_kl_chunks(self):
        self.model.to(torch.bfloat16)
        g, h, loss = dr.gradient(self.model, self.ids, self.att, self.mask, self.U, self.d, 1)
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(loss, 0)
        hh = h.repeat(13, 1).requires_grad_()
        U, d = self.U.repeat(13, 1), self.d.repeat(13, 1)
        chunked = dr.summed_kl(hh, hh.detach(), self.model.lm_head.weight, U, d, True)
        direct = kl_loss(hh, hh.detach(), self.model.lm_head.weight, U, d)
        torch.testing.assert_close(chunked, direct)
        chunked.backward()
        self.assertTrue(torch.isfinite(hh.grad).all())

    def test_cli_metadata_and_refuse_overwrite(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast
        from stamp_file import sha256, tokenizer_digest
        from rot_xcommon import checkpoint_hash
        rec = self.path/'rec'
        self.model.save_pretrained(rec)
        # Qwen2Tokenizer in the release stack adds its default end token when
        # reloading. Keep it inside the toy model's vocabulary, as in a real
        # checkpoint, instead of creating a 49th ID for a 48-row output head.
        vocab = {str(i): i for i in range(47)} | {'<|endoftext|>': 47}
        tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(
            WordLevel(vocab, unk_token='0')), unk_token='0')
        tok.save_pretrained(rec)
        artifact = dict(schema='wspc-diff-v1', tokenizer_sha256=tokenizer_digest(rec),
                        seqs_sha256=sha256(str(self.path/'seqs.jsonl')),
                        labels_sha256=sha256(str(self.path/'labels.npz')))
        (self.path/'meta.json').write_text(json.dumps(dict(artifact=artifact)))
        out = self.path/'cli'
        out.mkdir()
        (out/'job.log').write_text('job started')
        argv = ['diffrec.py', '--rec', str(rec), '--file', str(self.path), '--l0', '1',
                '--layers', '1+2+3', '--rank', '4', '--scales', '0.125+1', '--out', str(out)]
        with patch('sys.argv', argv), patch.object(dr.torch.cuda, 'is_available', return_value=True), \
             patch.object(dr, 'load_hf', return_value=self.model), patch.object(dr, 'collate', cpu_collate):
            dr.main()
            with self.assertRaises(AssertionError):
                dr.main()
        meta = json.loads((out/'rdiff.json').read_text())
        self.assertIsNone(meta['args']['max_tokens'])
        self.assertEqual(meta['sha256']['base'], checkpoint_hash(rec))
        self.assertEqual(meta['sha256']['seqs'], artifact['seqs_sha256'])
        self.assertEqual(meta['sha256']['rdiff'], sha256(str(out/'rdiff.npz')))
        self.assertEqual(meta['sha256']['edit'],
                         f"diffrec:{artifact['labels_sha256']}:1:1.0:{meta['calibration']['c']}")
        self.assertEqual((out/'job.log').read_text(), 'job started')
        artifact['tokenizer_sha256'] = 'bad'
        (self.path/'meta.json').write_text(json.dumps(dict(artifact=artifact)))
        with self.assertRaises(AssertionError):
            dr.validate_diff(self.path, rec, 48)

    def test_invalid_calibration(self):
        for before, scales, after in [(0, [1], [0]), (1, [1, 1], [0, 0]), (1, [1], [np.nan])]:
            with self.assertRaises(AssertionError):
                dr.choose_scale(before, scales, after)


if __name__ == '__main__':
    unittest.main()
