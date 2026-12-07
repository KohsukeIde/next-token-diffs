"""Offline CPU tests for cross-family ports (2026-12-03).
Usage: /usr/bin/python3 test_rot_xfam.py
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
from rot_xcommon import align_pairs, checkpoint_hash, paired_texts, assert_file_order


class CrossFamilyTests(unittest.TestCase):
    def check_pairs(self, src, rec, skip, want_i, want_j):
        i, j = align_pairs(src, rec, skip)
        np.testing.assert_array_equal(i, want_i)
        np.testing.assert_array_equal(j, want_j)
        self.assertEqual(i.dtype, np.int64)
        self.assertEqual(j.dtype, np.int64)
        self.assertTrue(np.all(np.diff(i) > 0) and np.all(np.diff(j) > 0))
        self.assertEqual(len(set(i.tolist())), len(i))
        self.assertEqual(len(set(j.tolist())), len(j))
        for a, b in zip(i, j):
            self.assertEqual(src[a + 1], rec[b + 1])
            self.assertGreaterEqual(a, skip)

    def test_alignment(self):
        self.check_pairs([0, 2, 4, 7], [0, 2, 4, 7], 1, [1, 2], [1, 2])
        self.check_pairs([0, None, 3, 5], [0, 1, 3, None, 5], 0, [1, 2], [1, 3])
        self.check_pairs([0, 4, 8], [0, 2, 4, 8], 0, [0, 1], [1, 2])
        self.check_pairs([0, 0, 2, 2, 3], [0, 0, 2, 2, 3], 1, [1, 2, 3], [1, 2, 3])
        self.check_pairs([0, 2], [0, 1, 2], 10, [], [])
        for src, rec, skip in [([0, 4, 3], [0, 3], 0), ([0, 3], [0, 4, 3], 0),
                               ([0, 3], [0, 4], 0), ([0, None], [0, 1], 0),
                               ([0, 1], [0, 1], -1), ([0, 1.5], [0, 1.5], 0)]:
            with self.assertRaises(AssertionError):
                align_pairs(src, rec, skip)

    def test_checkpoint_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            with self.assertRaises(AssertionError):
                checkpoint_hash(p)
            single = p / 'model.safetensors'
            single.write_bytes(b'one checkpoint')
            self.assertEqual(checkpoint_hash(p), hashlib.sha256(single.read_bytes()).hexdigest())
            index = p / 'model.safetensors.index.json'
            raw = json.dumps({'weight_map': {'z': 'b.safetensors', 'a': 'a.safetensors', 'b': 'b.safetensors'}}).encode()
            index.write_bytes(raw)
            with self.assertRaises(AssertionError):
                checkpoint_hash(p)
            single.unlink()
            with self.assertRaises(AssertionError):
                checkpoint_hash(p)
            (p / 'a.safetensors').write_bytes(b'A' * (1024 * 1024 + 7))
            (p / 'b.safetensors').write_bytes(b'B')
            self.assertEqual(checkpoint_hash(p), hashlib.sha256(raw + (p / 'a.safetensors').read_bytes() + b'B').hexdigest())
            (p / 'b.safetensors').write_bytes(b'C')
            self.assertNotEqual(checkpoint_hash(p), hashlib.sha256(raw + (p / 'a.safetensors').read_bytes() + b'B').hexdigest())
            index.write_bytes(raw + b'\n')
            self.assertEqual(checkpoint_hash(p), hashlib.sha256(raw + b'\n' + (p / 'a.safetensors').read_bytes() + b'C').hexdigest())
            index.write_text(json.dumps({'weight_map': {'x': '../a.safetensors'}}))
            with self.assertRaises(AssertionError):
                checkpoint_hash(p)

    def test_file_order(self):
        with tempfile.TemporaryDirectory() as d:
            src, rec = Path(d) / 'src.jsonl', Path(d) / 'rec.jsonl'
            rows = [{'ids': [1, 2], 'start': 1, 'id': k} for k in ['a', 'b', 'c']]
            def write_read(path, items):
                path.write_text(''.join(json.dumps(r) + '\n' for r in items))
                with path.open() as f:
                    return [(r['ids'], r['start'], r['id']) for r in map(json.loads, f)]
            ss = write_read(src, rows)
            assert_file_order(ss, write_read(rec, rows))
            for bad in [rows[::-1], rows[:-1], rows + rows[:1]]:
                with self.assertRaises(AssertionError):
                    assert_file_order(ss, write_read(rec, bad))

    def test_paired_texts_conventions(self):
        class Tokenizer:
            def __init__(self, table):
                self.table = table
            def decode(self, ids, clean_up_tokenization_spaces):
                assert clean_up_tokenization_spaces is False
                return ''.join(self.table[i] for i in ids)
        s = Tokenizer({0: '<bos>', 1: 'ab', 2: 'c'})
        r = Tokenizer({0: '<bos>', 1: 'a', 2: 'bc'})
        st, rt, sb, rb = paired_texts(s, r, [0, 1, 2], [0, 1, 2])
        self.assertEqual(st, '<bos>abc')
        self.assertEqual(st, rt)
        self.check_pairs(sb, rb, 0, [0, 2], [0, 2])
        with self.assertRaises(AssertionError):
            paired_texts(s, r, [0, 1, 2], [1, 2])

    def test_recipient_vocabulary(self):
        from rot_xcommon import read_diff
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / 'seqs.jsonl').write_text(json.dumps(dict(ids=[1, 250001, 2], start=1, id='a')) + '\n')
            ids = np.full((2, 40), -1, dtype=np.int32)
            ids[:, :2] = [1, 250001]
            lp_b = np.zeros((2, 40), dtype=np.float16)
            lp_e = lp_b.copy()
            lp_b[:, :2] = [-1, -2]
            lp_e[:, :2] = [-2, -1]
            np.savez(p / 'labels.npz', ids=ids, lp_b=lp_b, lp_e=lp_e,
                     ctail=np.zeros(2, np.float32), offset=np.array([0, 2], dtype=np.int64))
            seqs, lab = read_diff(p, 250002)
            self.assertEqual(len(seqs), 1)
            self.assertTrue(lab['strong'].all())
            np.testing.assert_array_equal(lab['d'][:, :2], [[-1, 1], [-1, 1]])
            self.assertTrue(np.all(lab['d'][ids < 0] == 0))
            with self.assertRaises(AssertionError):
                read_diff(p, 250001)

    def test_proxy_small_vocabulary(self):
        import torch
        from rot_xproxy import metrics
        torch.manual_seed(42)
        n, dim, vocab = 6, 4, 13
        hb = torch.randn(n, dim)
        he = hb + .1 * torch.randn(n, dim)
        w = torch.randn(vocab, dim)
        lab = dict(ids=np.tile(np.array([1, 3, -1], np.int32), (n, 1)),
                   d=np.tile(np.array([-.4, .7, 0], np.float32), (n, 1)),
                   strong=np.ones(n, dtype=bool))
        edited = metrics(hb, w, he, w, np.arange(n), lab, np.arange(3))
        for key in ('loop', 'random', 'strong'):
            self.assertGreater(edited[key]['kl_edit_base'], 0)
        self.assertEqual(edited['loop']['positions'], 3)
        self.assertEqual(edited['strong']['positions'], n)

    def test_offline_tokenizer(self):
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            self.skipTest('offline tokenizer test: transformers unavailable: ' + str(exc))
        roots = [Path(__file__).parent / 'models', Path.home() / '.cache/huggingface/hub']
        if 'HF_HUB_CACHE' in os.environ:
            roots.append(Path(os.environ['HF_HUB_CACHE']))
        if 'HF_HOME' in os.environ:
            roots.append(Path(os.environ['HF_HOME']) / 'hub')
        candidates = sorted({p.parent for root in roots if root.is_dir() for p in root.rglob('tokenizer_config.json')})
        if not candidates:
            self.skipTest('offline tokenizer test: no cached tokenizer_config.json found')
        tok = AutoTokenizer.from_pretrained(str(candidates[0]), local_files_only=True)
        text = 'Hello world. 日本語の文字境界。\nSpacing  preserved!'
        ids = tok(text, add_special_tokens=False)['input_ids']
        rec_ids = tok(tok.decode(ids, clean_up_tokenization_spaces=False), add_special_tokens=False)['input_ids']
        st, rt, sb, rb = paired_texts(tok, tok, ids, rec_ids)
        self.assertEqual(st, rt)
        i, j = align_pairs(sb, rb, 0)
        self.assertGreater(len(i), 0)
        self.assertEqual(len(i), len(j))
        print('offline tokenizer:', candidates[0])


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CrossFamilyTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    print('ALL TESTS PASSED (skipped: %d)' % len(result.skipped))
