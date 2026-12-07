"""CPU-only tests: /usr/bin/python3 test_rdiff2.py (no downloads/safetensors)."""
import copy
import contextlib
import io
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from rdiff2_write import BlockDelta, active_mask, trace_projection, write_rdiff
from rdiff2_apply import ActBg, trace_map, column_cosines
from rdiff_write import same_tokenizer


class Block(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = torch.nn.Linear(width, width, bias=False).double()

    def forward(self, x):
        return x + torch.tanh(self.mlp(x))


class Rdiff2Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(15)
        torch.manual_seed(15)

    def tensor(self, shape):
        return torch.tensor(self.rng.normal(size=shape), dtype=torch.float64)

    @torch.no_grad()
    def test_block_local_delta(self):
        base = torch.nn.ModuleList([Block(4), Block(4)])
        edit = copy.deepcopy(base)
        planted = self.tensor((4, 4))
        with torch.no_grad():
            edit[0].mlp.weight.add_(planted)
        x = self.tensor((2, 7, 4))
        inputs = {}
        handles = [block.mlp.register_forward_pre_hook(
            lambda module, args, l=l: inputs.__setitem__(l, args[0].clone())) for l, block in enumerate(edit)]
        capture = BlockDelta(base, edit, [0, 1])
        try:
            with torch.no_grad():
                y = edit[1](edit[0](x))
            torch.testing.assert_close(capture.values[0], inputs[0] @ planted.T)
            torch.testing.assert_close(capture.values[1], torch.zeros_like(x), atol=0, rtol=0)
            # A changed upstream state does not become a local write in layer 1.
            self.assertGreater(float((y-base[1](base[0](x))).norm()), 1.)
            self.assertFalse(torch.equal(inputs[1], base[0](x)))
            capture.clear()
            with torch.no_grad():
                edit[1](edit[0](x))
            self.assertEqual(set(capture.values), {0, 1})
        finally:
            capture.close()
            for h in handles:
                h.remove()
        self.assertFalse(edit[0].mlp._forward_hooks)

    def test_actbg_closed_form(self):
        a = self.tensor((400, 5)) + 2  # Deliberately non-centred.
        target = self.tensor((3, 5))
        g = a @ target.T
        mask = torch.arange(len(a)) < 40
        m = ActBg(5, 3)
        m.add(a[:17], g[:17], mask[:17]); m.add(a[17:], g[17:], mask[17:])
        C, intercept, ridge = m.solve(0., 1e-10)
        torch.testing.assert_close(a[mask] @ C.T, g[mask], atol=1e-7, rtol=1e-7)
        self.assertEqual(float(intercept.norm()), 0.)
        self.assertEqual(ridge, 0.)
        lam, mu = .03, .7
        bg = a.T @ a / len(a)
        act = a[mask].T @ a[mask] / int(mask.sum())
        Z = g[mask].T @ a[mask] / int(mask.sum())
        expected = torch.linalg.solve(act+mu*bg+lam*bg.trace()/5*torch.eye(5, dtype=torch.float64), Z.T).T
        solved, _, _ = m.solve(lam, mu)
        torch.testing.assert_close(solved, expected, atol=1e-12, rtol=1e-12)
        large, _, _ = m.solve(0., 1e6)
        self.assertLess(float((a @ large.T).norm()), float((a @ C.T).norm())*1e-4)
        empty = ActBg(5, 3)
        empty.add(a, g, torch.zeros(len(a), dtype=torch.bool))
        with self.assertRaises(AssertionError):
            empty.solve(.01, 1.)

    def test_trace_map(self):
        x = self.rng.normal(size=(300, 6)) + 5
        U = np.linalg.qr(self.rng.normal(size=(6, 3)))[0]
        y = self.rng.normal(size=(300, 8)) + x @ self.rng.normal(size=(6, 8))
        z = trace_projection(x, U)
        actual = trace_map(torch.tensor(y), torch.tensor(z)).numpy()
        xc, yc = x-x.mean(0), y-y.mean(0)
        S = xc.T @ xc / len(x)
        eps = 1e-6*np.trace(S)/6
        expected = (yc.T @ xc/len(x)) @ np.linalg.solve(S+eps*np.eye(6), U)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        # The specified epsilon causes O(1e-6) shrinkage, including exact linear maps.
        Q = np.linalg.qr(self.rng.normal(size=(9, 6)))[0]
        k = 1.7
        linear = trace_map(torch.tensor(k*x@Q.T+9), torch.tensor(z)).numpy()
        np.testing.assert_allclose(linear, k*Q@U, atol=3e-6, rtol=1e-5)
        z16 = z.astype(np.float16).astype(np.float64)
        rounded = trace_map(torch.tensor(k*x@Q.T+9), torch.tensor(z16)).numpy()
        np.testing.assert_allclose(rounded, k*Q@U, atol=2e-4, rtol=1e-3)
        np.testing.assert_allclose(column_cosines(torch.tensor(linear), torch.tensor(k*Q@U)), 1., atol=1e-10)

    def test_active_and_npz_contract(self):
        layers, offset, indices = [0, 1], np.array([0, 3, 8]), np.array([0, 1])
        bases = {l: np.linalg.qr(self.rng.normal(size=(6, 2)))[0] for l in layers}
        eig = {l: np.array([4., 1.]) for l in layers}
        gamma = {l: self.rng.normal(size=(8, 2)) for l in layers}
        norms = {l: np.arange(8, dtype=float) for l in layers}
        masks = {l: active_mask(norms[l], .25) for l in layers}
        np.testing.assert_array_equal(masks[0], [False]*6+[True]*2)
        np.testing.assert_array_equal(active_mask(np.ones(5), .21), [True, True, False, False, False])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'rdiff.npz'
            (Path(tmp)/'manifest.json').write_text('{}')
            write_rdiff(path, layers, bases, eig, gamma, offset, indices, norms, 'mlp', 'active', gamma, masks)
            with np.load(path, allow_pickle=False) as z:
                self.assertEqual(set(z.files), {'layers', 'offset', 'seq_index', 'delta_kind', 'basis'} |
                                 {f'{k}_{l}' for l in layers for k in ('U', 'eig', 'gamma', 'norm', 'Z', 'active')})
                self.assertEqual(str(z['delta_kind']), 'mlp')
                self.assertEqual(str(z['basis']), 'active')
                for l in layers:
                    self.assertEqual(z[f'norm_{l}'].dtype, np.float16)
                    self.assertEqual(z[f'Z_{l}'].dtype, np.float16)
                    self.assertEqual(z[f'Z_{l}'].shape, (8, 2))
                    np.testing.assert_array_equal(z[f'gamma_{l}'], gamma[l].astype(np.float16))
            with self.assertRaises(AssertionError):
                write_rdiff(path, layers, bases, eig, gamma, offset, indices, norms, 'mlp', 'active')
            self.assertTrue((Path(tmp)/'manifest.json').exists())
            path2 = Path(tmp)/'resid.npz'
            write_rdiff(path2, layers, bases, eig, gamma, offset, indices, norms, 'resid', 'all', active=masks)
            with np.load(path2) as z:
                self.assertNotIn('Z_0', z.files)

    def test_trace_only_cli_and_sequential_updates(self):
        # Run the real CLI control flow on a tiny CPU recipient; any source load fails.
        import rdiff2_apply
        from stamp_file import sha256

        class MLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.down_proj = torch.nn.Linear(4, 4, bias=False).double()

            def forward(self, x):
                return self.down_proj(torch.tanh(x))

        class Body(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
                for block in self.layers:
                    block.mlp = MLP()
                self.embed = torch.nn.Embedding(12, 4).double()

            def forward(self, input_ids, **kwargs):
                x = self.embed(input_ids)
                hs = [x]
                for block in self.layers:
                    x = x + block.mlp(x)
                    hs.append(x)
                return SimpleNamespace(hidden_states=hs)

        model = torch.nn.Module()
        model.model = Body()
        model.lm_head = torch.nn.Linear(4, 12, bias=False).double()
        initial = copy.deepcopy(model.state_dict())
        rows = [dict(ids=[(i+j) % 12 for j in range(6)], start=1, id=i) for i in range(10)]
        def collate(seqs, idx):
            ids = torch.tensor([seqs[i][0] for i in idx])
            return ids, torch.ones_like(ids), None, None
        def collect(model, seqs, pick, offset, max_tok):
            ids, att, _, _ = collate(seqs, pick)
            return model.model(ids).hidden_states[-1].reshape(-1, 4), np.arange(len(pick)*6)
        def metrics(*args):
            return {k: dict(reduction=float((args[2]-args[0]).norm()), kl_edit_base=0.) for k in ('loop', 'random')}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec, rd, srcfile, out = [root/k for k in ('rec', 'rd', 'text', 'out')]
            for d in (rec, rd, srcfile, out, rd/'tokenizer'):
                d.mkdir()
            (out/'manifest.json').write_text('{}')
            tokenizer = '{"model":{"vocab":{"a":0}}}'
            (rec/'tokenizer.json').write_text(tokenizer)
            (rd/'tokenizer'/'tokenizer.json').write_text(tokenizer)
            (srcfile/'seqs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            (srcfile/'labels.npz').write_bytes(b'fixture labels')
            offset, indices = np.arange(11)*6, np.arange(10)
            bases = {l: np.eye(4)[:, :2] for l in (0, 1)}
            eig = {l: np.array([4., 1.]) for l in (0, 1)}
            gamma = {l: self.rng.normal(size=(60, 2)) for l in (0, 1)}
            norms = {l: np.linalg.norm(gamma[l], axis=1) for l in (0, 1)}
            masks = {l: active_mask(norms[l], .5) for l in (0, 1)}
            z = {l: self.rng.normal(size=(60, 2)) for l in (0, 1)}
            write_rdiff(rd/'rdiff.npz', [0, 1], bases, eig, gamma, offset, indices, norms, 'mlp', 'active', z, masks)
            metadata = dict(vocab_size=12, args=dict(max_tokens=None, active_frac=.5), sha256=dict(
                base='source-hash', edit='edit-hash', seqs=sha256(str(srcfile/'seqs.jsonl')),
                rdiff=sha256(str(rd/'rdiff.npz')),
                tokenizer_files={'tokenizer.json': sha256(str(rd/'tokenizer'/'tokenizer.json'))}))
            (rd/'rdiff.json').write_text(json.dumps(metadata))
            seqs = [(r['ids'], r['start'], r['id']) for r in rows]
            lab = dict(offset=offset, strong=np.ones(60, dtype=bool))
            args = ['rdiff2_apply.py', '--rec', str(rec), '--rdiff', str(rd), '--src-file', str(srcfile),
                    '--src-base', str(root/'NONEXISTENT_SOURCE'), '--mapping', 'trace', '--objective', 'actbg',
                    '--mus', '0.1+1', '--lambdas', '.01+.1', '--map', '0:0+1:1', '--rank', '2',
                    '--proxy-file', str(srcfile), '--out', str(out)]
            def load(path, dtype):
                self.assertEqual(path, str(rec))
                return model
            def on_cpu(fn):
                def wrapped(*args, **kwargs):
                    if kwargs.get('device') == 'cuda':
                        kwargs['device'] = 'cpu'
                    return fn(*args, **kwargs)
                return wrapped
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(sys, 'argv', args))
                stack.enter_context(patch('torch.cuda.is_available', return_value=True))
                for name in ('zeros', 'tensor', 'as_tensor', 'eye'):
                    stack.enter_context(patch.object(torch, name, on_cpu(getattr(torch, name))))
                loader = stack.enter_context(patch('common.load_hf', side_effect=load))
                stack.enter_context(patch('common.collate', side_effect=collate))
                stack.enter_context(patch('rot_xcommon.checkpoint_hash', side_effect=lambda path: 'rec-hash' if path == str(rec) else self.fail('source hashed')))
                stack.enter_context(patch('rot_xcommon.read_diff', return_value=(seqs, lab)))
                stack.enter_context(patch('rot_common.partition', return_value=dict(loop=[0], random=[1])))
                stack.enter_context(patch('rot_adt.validate_partition'))
                stack.enter_context(patch('rot_proxy.collect_hidden', side_effect=collect))
                stack.enter_context(patch('rot_xproxy.metrics', side_effect=metrics))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                rdiff2_apply.main()
                self.assertEqual(loader.call_count, 1)
            result = json.loads((out/'apply.json').read_text())
            self.assertEqual(len(result['lambdas']), 4)
            self.assertEqual(result['held_sequences'], [9])
            for item in result['lambdas']:
                self.assertEqual(set(item['pairs']), {'0:0', '1:1'})
                self.assertGreater(item['pairs']['1:1']['delta_fro'], 0)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, initial[key], atol=0, rtol=0)
            self.assertTrue((out/'manifest.json').exists())

    def test_tokenizer_reserialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            b, e = Path(tmp)/'base', Path(tmp)/'edit'
            b.mkdir(); e.mkdir()
            (b/'tokenizer.json').write_text('{"model":{"vocab":{"a":0,"b":1}}}')
            (e/'tokenizer.json').write_text('{ "model": { "vocab": {"b":1,"a":0} } }')
            same_tokenizer(b, e, 2, 2)
            (e/'tokenizer.json').write_text('{"model":{"vocab":{"a":1,"b":0}}}')
            with self.assertRaises(AssertionError):
                same_tokenizer(b, e, 2, 2)


if __name__ == '__main__':
    unittest.main()
