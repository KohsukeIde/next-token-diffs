"""How much of one next-token diff is explained by others, token by token (2026-12-03, line S2-rotation-diff).

Question behind it: is the change of predictions of a model TRAINED on an edit's diff the sum of (a) the change that
the rotation edit makes with no training and (b) a constant bias on tokens? All files are next-token diffs of the SAME
base model on the SAME text (as in diff_compare.py); a bias is a vector over the vocabulary (fit_bias.py's bias.npy).
On the (position, slot) pairs that the target and every part file store, with d = lp_changed - lp_base, weights
w = the base's probability, and every d centred at its position (weighted mean over that position's kept slots
removed; for a bias this removes its gauge and the position's normaliser to first order), a weighted least-squares fit
    d_target = sum_k beta_k * d_k
is solved for every subset of the parts from one Gram matrix. Reported per subset: R^2 (share of the target's weighted
variance) and the betas; also the pairwise correlations. The same on the 'strong' positions (top decile of the
target's size, as diff_compare.py).
    python diff_decomp.py --target DIFF_DIR --part rot=DIFF_DIR [--part ...] [--bias bias=FILE.npy ...] --out DIR
Reads labels.npz (numpy only); the folders must list the same sequences (seqs.jsonl byte-identical).
"""
import argparse
import itertools
import json
import os

import numpy as np

from diff_compare import file_hash, shared


def position_grams(target, parts, biases, chunk=20000):
    """Per position: the weighted Gram matrix of [target, parts..., biases...] (centred per position), the weight sum
    and the number of kept slots. target / parts: dicts with ids, lp_b, lp_e [n, k]; biases: list of [V] vectors."""
    ids = target['ids']
    n, m = ids.shape[0], 1 + len(parts) + len(biases)
    G = np.zeros((n, m, m), dtype=np.float32)
    wsum, kept = np.zeros(n), np.zeros(n, dtype=np.int32)
    for start in range(0, n, chunk):
        sl = slice(start, min(n, start + chunk))
        it = ids[sl]
        ok = it >= 0
        cols = [np.where(ok, target['lp_e'][sl].astype(np.float64) - target['lp_b'][sl].astype(np.float64), 0.)]
        for P in parts:
            j = shared(it, P['ids'][sl])
            ok &= j >= 0
            jj = np.where(j >= 0, j, 0)
            cols.append(np.take_along_axis(P['lp_e'][sl].astype(np.float64), jj, 1) - np.take_along_axis(P['lp_b'][sl].astype(np.float64), jj, 1))
        for b in biases:
            cols.append(b[np.where(it >= 0, it, 0)].astype(np.float64))
        w = np.where(ok, np.exp(target['lp_b'][sl].astype(np.float64)), 0.)
        tot = w.sum(1, keepdims=True)
        safe = np.where(tot > 0, tot, 1.)
        cen = [np.where(ok, c - (w * np.where(ok, c, 0.)).sum(1, keepdims=True) / safe, 0.) for c in cols]
        D = np.stack(cen, 2)                                    # [rows, slots, m]
        G[sl] = np.einsum('rs,rsa,rsb->rab', w, D, D).astype(np.float32)
        wsum[sl] = tot[:, 0]
        kept[sl] = ok.sum(1)
    return G, wsum, kept


def fit(g):
    """R^2 and betas of the target (index 0) on every subset of the other columns of a Gram matrix."""
    m = g.shape[0]
    out = {}
    for r in range(1, m):
        for sub in itertools.combinations(range(1, m), r):
            A = g[np.ix_(sub, sub)]
            y = g[np.ix_(sub, (0,))][:, 0]
            beta = np.linalg.solve(A, y)
            out['+'.join(str(i) for i in sub)] = dict(r2=float(beta @ y / g[0, 0]), beta=[float(x) for x in beta])
    return out


def correlations(g):
    d = np.sqrt(np.diag(g))
    return (g / np.outer(d, d)).tolist()


def summarise(G, wsum, kept, names):
    use = kept >= 5
    assert use.sum() > 1000, 'too few positions with shared slots'
    size = np.where(use, G[:, 0, 0] / np.where(wsum > 0, wsum, 1.), 0.)
    strong = use & (size >= np.quantile(size[use], 0.9))
    res = dict(names=names, positions=int(len(kept)), positions_used=int(use.sum()), mean_kept_slots=float(kept.mean()))
    for tag, mask in (('all', use), ('strong', strong)):
        g = G[mask].astype(np.float64).sum(0)
        assert g[0, 0] > 0 and all(g[i, i] > 0 for i in range(len(names))), 'a column without variance'
        fits = fit(g)
        res[tag] = dict(positions=int(mask.sum()), correlations=correlations(g),
                        fits={'+'.join(names[int(i)] for i in k.split('+')): v for k, v in fits.items()})
    return res


def load(path):
    with np.load(os.path.join(path, 'labels.npz')) as z:
        return {k: z[k] for k in ('ids', 'lp_b', 'lp_e', 'offset')}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--target', required=True)
    p.add_argument('--part', action='append', default=[], help='name=DIFF_DIR')
    p.add_argument('--bias', action='append', default=[], help='name=FILE.npy (a vector over the vocabulary)')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    assert a.part or a.bias
    path = os.path.join(a.out, 'decomp.json')
    assert not os.path.exists(path), path
    h = file_hash(os.path.join(a.target, 'seqs.jsonl'))
    T = load(a.target)
    names, parts, biases = ['target'], [], []
    for spec in a.part:
        name, d = spec.split('=', 1)
        assert file_hash(os.path.join(d, 'seqs.jsonl')) == h, f'{d} is not on the same text'
        P = load(d)
        assert np.array_equal(P['offset'], T['offset']), 'different positions'
        names.append(name)
        parts.append(P)
    for spec in a.bias:
        name, f = spec.split('=', 1)
        b = np.load(f)
        assert b.ndim == 1 and b.shape[0] > int(T['ids'].max()), (b.shape, int(T['ids'].max()))
        names.append(name)
        biases.append(b.astype(np.float64))
    G, wsum, kept = position_grams(T, parts, biases)
    res = summarise(G, wsum, kept, names)
    res.update(target=a.target, parts=a.part, biases=a.bias, seqs_sha256=h)
    os.makedirs(a.out, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(res, f, indent=1)
    for tag in ('all', 'strong'):
        print(tag, json.dumps({k: (round(v['r2'], 4), [round(x, 3) for x in v['beta']]) for k, v in res[tag]['fits'].items()}), flush=True)


if __name__ == '__main__':
    main()
