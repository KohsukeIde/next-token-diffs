"""Local NumPy-only checks: /usr/bin/python3 test_rot_jfit.py (no downloads)."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from rot_jfit import (WordSums, shared_means, fit_j, mean_cosine, overlaps,
                      write_results, RESULT_KEYS, BASIS_LAYOUT, token_words,
                      carry_split, fit_j_seeded, seed_positions, seed_means, cross_seeds)
from rdiff_apply_b import load_bases
from rdiff_limit_j import load_maps


def fit_j_loose(x, y, fit):
    """fit_j without its full-rank check, for a world whose generic words span a subspace only."""
    from rot_jfit import unit_rows
    mx, my = x[fit].mean(0), y[fit].mean(0)
    u, _, vh = np.linalg.svd(unit_rows(y[fit] - my).T @ unit_rows(x[fit] - mx), full_matrices=False)
    return u @ vh, mx, my


class JFitTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2026)

    def orthogonal(self, dt, ds):
        return np.linalg.qr(self.rng.normal(size=(dt, ds)))[0]

    def test_carry_split_identity(self):
        R = self.orthogonal(30, 10)
        x, y = self.rng.normal(size=(50, 10)), self.rng.normal(size=(50, 30))
        r = carry_split(x, y, R)
        self.assertAlmostEqual(r['cosine'], mean_cosine(x, y, R), places=12)
        self.assertEqual(r['rows'], 50)
        # a recipient direction inside the image has ceiling 1; one orthogonal to it is refused (ceiling 0)
        inside = carry_split(x, x @ R.T, R)
        self.assertAlmostEqual(inside['ceiling'], 1, places=12)
        self.assertAlmostEqual(inside['cosine'], 1, places=12)
        # a random 10-dimensional image holds about sqrt(10 / 30) of a random direction's length
        self.assertLess(abs(r['ceiling'] - np.sqrt(10 / 30)), .05)

    def test_seeded_fit_carries_unseen_directions(self):
        ds, dt = 12, 40
        Q = self.orthogonal(dt, ds)
        # generic words live in the first 8 source dimensions only: the generic fit cannot learn where the last 4 go
        x = np.zeros((600, ds)); x[:, :8] = self.rng.normal(size=(600, 8))
        y = x @ Q.T + self.rng.normal(size=(600, dt)) * 1e-3
        fit = np.arange(500)
        R0, mx, my = fit_j_loose(x, y, fit)
        xs = np.zeros((6, ds)); xs[:, 8:] = self.rng.normal(size=(6, 4))
        ys = xs @ Q.T
        self.assertLess(abs(carry_split(xs, ys, R0)['cosine']), .5)
        R1 = fit_j_seeded(x, y, fit, mx, my, xs, ys, 1.0)
        np.testing.assert_allclose(R1.T @ R1, np.eye(ds), atol=1e-10)
        self.assertGreater(carry_split(xs, ys, R1)['cosine'], .999)
        # the generic words keep their fit
        self.assertGreater(mean_cosine(x[500:] - mx, y[500:] - my, R1), .999)
        # other positions of the same contrast (held rows) are carried too
        xh = np.zeros((6, ds)); xh[:, 8:] = xs[:, 8:] + self.rng.normal(size=(6, 4)) * .05
        self.assertGreater(carry_split(xh, xh @ Q.T, R1)['cosine'], .99)

    def test_seed_positions(self):
        # two sequences; row k of a sequence is the prediction at position start - 1 + k
        starts, lengths = [3, 2], [7, 5]
        offset = np.array([0, 4, 7])
        ids = np.full((7, 4), -1, dtype=np.int32)
        lp_e = np.zeros((7, 4), dtype=np.float16); lp_b = np.zeros((7, 4), dtype=np.float16)
        def put(row, toks, pe, pb):
            ids[row, :len(toks)] = toks
            lp_e[row, :len(toks)] = np.log(pe); lp_b[row, :len(toks)] = np.log(pb)
        put(0, [10, 11], [.9, .05], [.1, .8])        # seq 0, pos 2: 10 up by .8, 11 down by .75
        put(1, [10, 11], [.5, .45], [.45, .5])       # pos 3: gain .05, below the threshold
        put(2, [12, 13, 14], [.6, .2, .1], [.2, .6, .1])   # pos 4: 12 up .4, 13 down .4
        put(3, [12, 13], [.7, .2], [.2, .7])         # pos 5: 12 up .5, 13 down .5
        put(4, [20, 21], [.8, .1], [.1, .8])         # seq 1, pos 1: below skip_first
        put(5, [20, 21], [.8, .1], [.1, .8])         # pos 2
        put(6, [20, 21], [.8, .18], [.6, .2])        # pos 3: 20 up .2, 21 down .02 < gain / 2
        got = seed_positions(ids, lp_e, lp_b, offset, starts, lengths, [6, 4], 2, .1, 2)
        self.assertEqual([(i, p, u, d) for i, p, u, d, _ in got], [(0, 2, 10, 11), (0, 5, 12, 13), (1, 2, 20, 21)])
        self.assertAlmostEqual(got[0][4], .8, places=2)
        # the token budget (stops) and the per-sequence cap are respected
        got = seed_positions(ids, lp_e, lp_b, offset, starts, lengths, [5, 2], 2, .1, 5)
        self.assertEqual([(i, p) for i, p, *_ in got], [(0, 2), (0, 4)])
        with self.assertRaises(AssertionError):
            seed_positions(ids, lp_e, lp_b, np.array([0, 3, 7]), starts, lengths, [6, 4], 2, .1, 2)

    def test_cross_seeds(self):
        seeds = [(0, 4, 10, 11, .5), (0, 6, 10, 12, .4), (1, 3, 10, 11, .3), (1, 5, 13, 11, .3)]
        aligned = {0: (np.array([2, 4, 5]), np.array([1, 2, 3])), 1: (np.array([3, 5]), np.array([7, 9]))}
        src_words = {10: ' German', 11: ' French', 13: ' Hindi'}          # 12 has no common string
        rec_words = {70: ' German', 71: ' French'}                          # ' Hindi' is not one recipient token
        kept, carried = cross_seeds(seeds, aligned, src_words, rec_words)
        # seed 2 of sequence 0 has an unpaired position and an unshared token; seed 2 of sequence 1 an unshared token
        self.assertEqual(kept, [(0, 4, 10, 11, .5), (1, 3, 10, 11, .3)])
        self.assertEqual(carried, [(0, 2, 70, 71, .5), (1, 7, 70, 71, .3)])
        # a string held by two recipient tokens resolves to the lowest id
        _, carried = cross_seeds(seeds[:1], aligned, src_words, {75: ' German', 70: ' German', 71: ' French'})
        self.assertEqual(carried, [(0, 2, 70, 71, .5)])

    def test_seed_means(self):
        seeds = [(0, 5, 1, 2, .5), (9, 7, 1, 2, .4), (10, 3, 1, 2, .3), (10, 4, 3, 4, .3)]
        grads = np.array([[1., 0.], [0., 4.], [3., 0.], [5., 5.]])
        m = seed_means(seeds, grads, lambda i: i % 10 == 9)
        np.testing.assert_array_equal(m[(1, 2)][0], [4., 0.]); self.assertEqual(m[(1, 2)][1], 2)
        np.testing.assert_array_equal(m[(1, 2)][2], [0., 4.]); self.assertEqual(m[(1, 2)][3], 1)
        self.assertEqual(m[(3, 4)][1], 1); self.assertEqual(m[(3, 4)][3], 0)

    def test_word_sums(self):
        s, t = WordSums(2), WordSums(3)
        s.add(['a', 'b', 'a', None], [[1, 2], [3, 4], [5, 6], [99, 99]])
        s.add(['b', 'c', 'only_s', 'only_s'], [[7, 8], [1, 1], [2, 2], [2, 2]])
        t.add(['a', 'b', 'a', 'b', 'c', 'c', 'only_t', 'only_t'], np.arange(24).reshape(8, 3))
        self.assertEqual(s.counts, {'a': 2, 'b': 2, 'c': 1, 'only_s': 2})
        self.assertEqual(s.sums['a'].dtype, np.float64)
        np.testing.assert_array_equal(s.sums['a'], [6, 8])
        words, x, y = shared_means(s, t, 2)
        self.assertEqual(words, ['a', 'b'])
        np.testing.assert_array_equal(x, [[3, 4], [5, 6]])
        np.testing.assert_array_equal(y, [[3, 4, 5], [6, 7, 8]])
        with self.assertRaises(AssertionError):
            s.add(['bad'], [[np.nan, 0]])
        with self.assertRaises(AssertionError):
            shared_means(s, t, 3)

    def test_planted_j(self):
        Q = self.orthogonal(40, 12)
        x = self.rng.normal(size=(1000, 12)) + 3
        y = x @ Q.T + self.rng.normal(size=(1000, 40)) * .001 + 7
        fit, held = np.arange(800), np.arange(800, 1000)
        R, mx, my = fit_j(x, y, fit)
        np.testing.assert_allclose(R.T@R, np.eye(12), atol=1e-12)
        self.assertLess(np.linalg.norm(R-Q), .002)
        self.assertGreater(mean_cosine(x[held]-mx, y[held]-my, R), .999)
        self.assertLess(abs(mean_cosine(x[held]-mx, y[held]-my, self.orthogonal(40, 12))), .12)
        # Held words cannot affect centring or the fitted rotation.
        y[held] *= 100
        R2, mx2, my2 = fit_j(x, y, fit)
        np.testing.assert_array_equal(R, R2)
        np.testing.assert_array_equal(mx, mx2)
        np.testing.assert_array_equal(my, my2)

    def test_linear_readout_world(self):
        ds, dt, vocab = 8, 16, 160
        Q = self.orthogonal(dt, ds)
        # A signed permutation preserves the symmetric state's empirical measure,
        # but rotates every paired state differently from the readout map.
        P = np.roll(np.eye(ds), 3, axis=0) * self.rng.choice([-1, 1], size=ds)
        Q2 = Q @ P
        x = np.r_[np.eye(ds), -np.eye(ds)] * 2
        y = x @ Q2.T
        Ws = self.rng.normal(size=(vocab, ds))
        Wt = Ws @ Q.T
        def softmax(z):
            e = np.exp(z-z.max(1, keepdims=True))
            return e/e.sum(1, keepdims=True)
        ps, pt = softmax(x@Ws.T), softmax(y@Wt.T)
        # For each next-word label use every state once. Score gradients include
        # the softmax normalizer, not just the corresponding readout weight.
        s, t = WordSums(ds), WordSums(dt)
        for w in range(vocab):
            s.add([w]*len(x), Ws[w] - ps@Ws)
            t.add([w]*len(y), Wt[w] - pt@Wt)
        _, js, jt = shared_means(s, t, len(x))
        np.testing.assert_allclose(jt, js@Q.T, atol=1e-14)
        RJ, mx, my = fit_j(js, jt, np.arange(120))
        np.testing.assert_allclose(RJ, Q, atol=1e-13)
        # Independent direct state Procrustes, to detect transpose mistakes.
        u, _, vh = np.linalg.svd((y-y.mean(0)).T@(x-x.mean(0)), full_matrices=False)
        Rfwd = u@vh
        np.testing.assert_allclose(Rfwd, Q2, atol=1e-13)
        self.assertGreater(np.linalg.norm(RJ-Rfwd), 2)
        self.assertGreater(mean_cosine(js[120:]-mx, jt[120:]-my, RJ), .999999)
        self.assertLess(abs(mean_cosine(js[120:]-mx, jt[120:]-my, Rfwd)), .25)

    def test_overlap(self):
        Q = self.orthogonal(256, 16)
        same = overlaps(Q, Q)
        self.assertAlmostEqual(same['image'], 1)
        self.assertAlmostEqual(same['diagonal'], 1)
        vals = [overlaps(Q, self.orthogonal(256, 16)) for _ in range(40)]
        self.assertLess(abs(np.mean([v['image'] for v in vals])-16/256), .01)
        self.assertLess(np.mean([v['diagonal'] for v in vals]), .07)
        # Equal images do not imply equal maps.
        perm = np.roll(np.eye(16), 1, axis=0)
        self.assertAlmostEqual(overlaps(Q, Q@perm)['image'], 1)
        self.assertLess(overlaps(Q, Q@perm)['diagonal'], 1e-14)

    def test_output_contract(self):
        pairs = [(2, 3), (2, 5)]
        maps = {pair: (self.orthogonal(9, 4), self.orthogonal(9, 4), 1.7) for pair in pairs}
        U = self.orthogonal(4, 2)
        bases = {f'{key}_{s}_{t}': k*(rj if key in ('plain', 'matched') else rf)@U
                 for (s, t), (rj, rf, k) in maps.items() for key in BASIS_LAYOUT}
        report = dict(args={}, sha256={}, pairs={}, words={}, gradient_dtype={}, basis_layout=BASIS_LAYOUT, seconds=0.)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/'manifest.json').write_text('{}')
            (out/'log.txt').write_text('started')
            write_results(out, pairs, maps, report, bases)
            self.assertEqual(set(json.loads((out/'jfit.json').read_text())), RESULT_KEYS)
            with np.load(out/'jmap.npz', allow_pickle=False) as z:
                self.assertEqual(set(z.files), {'pairs'} | {f'{key}_{s}_{t}' for s, t in pairs for key in ('RJ', 'Rfwd', 'k')})
                self.assertEqual(z['pairs'].dtype, np.int64)
                for s, t in pairs:
                    for key in ('RJ', 'Rfwd'):
                        self.assertEqual(z[f'{key}_{s}_{t}'].dtype, np.float32)
                        self.assertEqual(z[f'{key}_{s}_{t}'].shape, (9, 4))
            for which, index in [('RJ', 0), ('Rfwd', 1)]:
                loaded = load_maps(out/'jmap.npz', pairs, which)
                for pair in pairs:
                    np.testing.assert_array_equal(loaded[pair][0], maps[pair][index].astype(np.float32))
            for key in BASIS_LAYOUT:
                loaded = load_bases(out/'basis.npz', pairs, 2, key)
                for s, t in pairs:
                    np.testing.assert_array_equal(loaded[s, t], bases[f'{key}_{s}_{t}'].astype(np.float32))
            with self.assertRaises(AssertionError):
                write_results(out, pairs, maps, report, bases)
            (out/'jmap.npz').unlink()
            (out/'jfit.json').unlink()
            with self.assertRaises(AssertionError):
                write_results(out, pairs, maps, report, bases)
            (out/'basis.npz').unlink()
            write_results(out, pairs, maps, report)
            self.assertFalse((out/'basis.npz').exists())

    def test_token_strings(self):
        class Tokenizer:
            all_special_ids = [0]
            def __init__(self, words):
                self.words = words
            def get_vocab(self):
                return {str(i): i for i in range(len(self.words))}
            def decode(self, ids):
                return self.words[ids[0]]
        st, rt = Tokenizer(['special', '', 'cat', ' dog', 'other']), Tokenizer(['special', 'cat', 'dog', ' dog'])
        s, t = token_words(st, rt, False)
        self.assertEqual(s, {2: 'cat', 3: ' dog'})
        self.assertEqual(t, {1: 'cat', 3: ' dog'})


if __name__ == '__main__':
    unittest.main()
