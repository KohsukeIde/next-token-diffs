"""Tests of diff_decomp.py on synthetic diffs (local /usr/bin/python3, numpy only; run as a script)."""
import numpy as np

import diff_decomp as dd


def world(n=6000, k=12, V=400, seed=0, b_rot=0.7, b_bias=1.3, noise=0.05, shuffle_part=True):
    """A target whose centred change is b_rot * (the part's change) + b_bias * bias + noise, on shared tokens."""
    rng = np.random.default_rng(seed)
    ids = np.stack([rng.choice(V, k, replace=False) for _ in range(n)])
    lp_b = np.log(rng.dirichlet(np.ones(k), n))
    d_rot = rng.normal(size=(n, k))
    bias = rng.normal(size=V)
    d_t = b_rot * d_rot + b_bias * bias[ids] + noise * rng.normal(size=(n, k)) + rng.normal(size=(n, 1))  # + a shift per position
    T = dict(ids=ids, lp_b=lp_b.astype(np.float32), lp_e=(lp_b + d_t).astype(np.float32), offset=np.arange(n))
    perm = np.stack([rng.permutation(k) for _ in range(n)]) if shuffle_part else np.tile(np.arange(k), (n, 1))
    P = dict(ids=np.take_along_axis(ids, perm, 1), lp_b=np.take_along_axis(lp_b, perm, 1).astype(np.float32),
             lp_e=np.take_along_axis(lp_b + d_rot + 3.0, perm, 1).astype(np.float32), offset=np.arange(n))
    return T, P, bias


def test_recovers_planted_sum():
    T, P, bias = world()
    G, wsum, kept = dd.position_grams(T, [P], [bias], chunk=1000)
    assert (kept == 12).all()
    res = dd.summarise(G, wsum, kept, ['target', 'rot', 'bias'])
    both = res['all']['fits']['rot+bias']
    assert both['r2'] > 0.995 and abs(both['beta'][0] - 0.7) < 0.02 and abs(both['beta'][1] - 1.3) < 0.02, both
    assert res['all']['fits']['rot']['r2'] < 0.5 and res['all']['fits']['bias']['r2'] < 0.9
    assert res['all']['fits']['rot']['r2'] + res['all']['fits']['bias']['r2'] > 0.9      # independent parts add up
    assert abs(res['all']['correlations'][1][2]) < 0.05                                      # rot and bias unrelated


def test_missing_slots_are_dropped():
    T, P, bias = world(n=3000)
    P['ids'][:, :4] = -1                                           # the part file lacks four of the target's tokens
    G, wsum, kept = dd.position_grams(T, [P], [bias], chunk=700)
    assert (kept == 8).all()
    res = dd.summarise(G, wsum, kept, ['target', 'rot', 'bias'])
    assert res['all']['fits']['rot+bias']['r2'] > 0.99


def test_unrelated_part_explains_nothing():
    T, P, bias = world(b_rot=0.0, n=4000)
    G, wsum, kept = dd.position_grams(T, [P], [bias])
    res = dd.summarise(G, wsum, kept, ['target', 'rot', 'bias'])
    assert res['all']['fits']['rot']['r2'] < 0.01 and res['all']['fits']['bias']['r2'] > 0.99


def test_fit_matches_lstsq():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 3))
    y = X @ np.array([0.5, -1.0, 2.0]) + 0.1 * rng.normal(size=500)
    M = np.column_stack([y, X])
    g = M.T @ M
    f = dd.fit(g)
    ref = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(f['1+2+3']['beta'], ref, atol=1e-8)
    assert f['1+2+3']['r2'] >= max(f['1']['r2'], f['2']['r2'], f['3']['r2'], f['1+2']['r2'])


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
