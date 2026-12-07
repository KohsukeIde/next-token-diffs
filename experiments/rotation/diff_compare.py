"""Compare two next-token diffs of the SAME base model on the SAME text (2026-12-03, line S2-rotation-diff).
Usage: python diff_compare.py --a DIFF_DIR --b DIFF_DIR --out DIR [--chunk 20000]

A next-token diff stores, per position, up to 40 token slots with the base model's and the changed model's
log-probabilities. Two changed versions of one base model (for example the base with a rotation edit written in, and
the base trained on a diff file) can therefore be compared token by token on the slots both files store (the base's own
top tokens are in both). With d = lp_changed - lp_base on shared slots and weights w = the base's probability:
  * r_weighted: weighted Pearson correlation of d_a and d_b over all shared (position, slot) pairs;
  * r_centred: the same after removing, at every position, the weighted mean of d over that position's shared slots
    (a uniform shift of all log-probabilities at a position is not a change of preference among these tokens);
  * size_spearman: do the two changes act at the same POSITIONS? Spearman correlation over positions of the weighted
    variance of d (how much each change reshuffles that position);
  * top_sign_agree: at positions where a's change is large (top decile of its size), the share where b moves a's most
    changed token in the same direction, and the share where the token a raises most is also raised by b;
  * the same four on the top decile of positions by a's size ("strong").
Reads labels.npz only (numpy); the two folders must list the same sequences (seqs.jsonl byte-identical).
"""
import argparse
import hashlib
import json
import os
import numpy as np


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def shared(ids_a, ids_b):
    """For each row, the slot of b holding the same token as each slot of a (-1 if none)."""
    eq = (ids_a[:, :, None] == ids_b[:, None, :]) & (ids_a[:, :, None] >= 0)
    has = eq.any(2)
    return np.where(has, eq.argmax(2), -1)


def rank(x):
    """Average ranks for tied values, as required by Spearman correlation."""
    order = np.argsort(x, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(x[order]) != 0) + 1]
    ends = np.r_[starts[1:], len(x)]
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.repeat((starts + ends - 1) / 2, ends - starts)
    return r


class Corr:
    def __init__(self):
        self.s = np.zeros(6, dtype=np.float64)

    def add(self, w, x, y):
        self.s += np.array([w.sum(), (w * x).sum(), (w * y).sum(), (w * x * x).sum(), (w * y * y).sum(), (w * x * y).sum()])

    def value(self):
        n, sx, sy, sxx, syy, sxy = self.s
        assert n > 0
        vx, vy = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
        assert vx > 0 and vy > 0, 'a change without variance'
        return float((sxy / n - sx * sy / n ** 2) / np.sqrt(vx * vy))


def compare(A, B, chunk=20000):
    ia, ib = A['ids'], B['ids']
    assert ia.shape[0] == ib.shape[0] and np.array_equal(A['offset'], B['offset']), 'different positions'
    n = ia.shape[0]
    allc, cen = Corr(), Corr()
    size_a, size_b = np.zeros(n), np.zeros(n)
    top_same, top_up, count_shared, base_gap = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(n, dtype=np.int32), 0.
    rows_data = []
    for start in range(0, n, chunk):
        sl = slice(start, min(n, start + chunk))
        m = shared(ia[sl], ib[sl])
        ok = m >= 0
        j = np.where(ok, m, 0)
        lb_a = A['lp_b'][sl].astype(np.float64); le_a = A['lp_e'][sl].astype(np.float64)
        lb_b = np.take_along_axis(B['lp_b'][sl].astype(np.float64), j, 1); le_b = np.take_along_axis(B['lp_e'][sl].astype(np.float64), j, 1)
        da, db = np.where(ok, le_a - lb_a, 0.), np.where(ok, le_b - lb_b, 0.)
        w = np.where(ok, np.exp(lb_a), 0.)
        base_gap = max(base_gap, float(np.abs(np.where(ok, lb_a - lb_b, 0.)).max()))
        allc.add(w, da, db)
        tot = w.sum(1, keepdims=True); safe = np.where(tot > 0, tot, 1.)
        ca, cb = np.where(ok, da - (w * da).sum(1, keepdims=True) / safe, 0.), np.where(ok, db - (w * db).sum(1, keepdims=True) / safe, 0.)
        cen.add(w, ca, cb)
        size_a[sl] = (w * ca * ca).sum(1) / safe[:, 0]; size_b[sl] = (w * cb * cb).sum(1) / safe[:, 0]
        count_shared[sl] = ok.sum(1)
        k = np.abs(np.where(ok, ca, 0.)).argmax(1); r = np.arange(len(k))
        top_same[sl] = np.sign(ca[r, k]) == np.sign(cb[r, k])
        up = np.where(ok, ca, -np.inf).argmax(1)
        top_up[sl] = cb[r, up] > 0
        rows_data.append((w, ca, cb))
    use = count_shared >= 5
    assert use.sum() > 1000, 'too few positions with shared slots'
    strong = use & (size_a >= np.quantile(size_a[use], 0.9))
    sc, wc = Corr(), 0
    for (w, ca, cb), start in zip(rows_data, range(0, n, chunk)):
        mk = strong[start:start + len(w)]
        if mk.any():
            sc.add(w[mk], ca[mk], cb[mk])
    idx = np.flatnonzero(use)
    if len(idx) > 300000:
        idx = np.random.default_rng(0).choice(idx, 300000, replace=False)
    return dict(positions=int(n), positions_with_5_shared_slots=int(use.sum()), mean_shared_slots=float(count_shared.mean()),
                max_base_logprob_gap_on_shared_slots=base_gap, r_weighted=allc.value(), r_centred=cen.value(),
                r_centred_strong=sc.value(), size_spearman=float(np.corrcoef(rank(size_a[idx]), rank(size_b[idx]))[0, 1]),
                top_sign_agree=float(top_same[strong].mean()), top_raised_also_raised=float(top_up[strong].mean()),
                mean_size_a=float(size_a[use].mean()), mean_size_b=float(size_b[use].mean()), strong_positions=int(strong.sum()))


def main():
    p = argparse.ArgumentParser()
    for key in ('a', 'b', 'out'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--chunk', type=int, default=20000)
    a = p.parse_args()
    ha, hb = file_hash(os.path.join(a.a, 'seqs.jsonl')), file_hash(os.path.join(a.b, 'seqs.jsonl'))
    assert ha == hb, 'the two files are not on the same text'
    with np.load(os.path.join(a.a, 'labels.npz')) as z:
        A = {k: z[k] for k in ('ids', 'lp_b', 'lp_e', 'offset')}
    with np.load(os.path.join(a.b, 'labels.npz')) as z:
        B = {k: z[k] for k in ('ids', 'lp_b', 'lp_e', 'offset')}
    res = compare(A, B, a.chunk)
    res.update(a=a.a, b=a.b, seqs_sha256=ha)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'compare.json')
    assert not os.path.exists(path)
    with open(path, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k not in ('a', 'b', 'seqs_sha256')}), flush=True)


if __name__ == '__main__':
    main()
