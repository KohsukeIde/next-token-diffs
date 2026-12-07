"""Tests of bias_head.py's pure functions (local /usr/bin/python3, numpy only; run as a script)."""
import json
import os
import tempfile

import numpy as np

import bias_head as bh


def world(n=4000, d=48, V=300, seed=0):
    rng = np.random.default_rng(seed)
    common = rng.normal(size=d) * 2.0                                # the part every state shares
    y = common + rng.normal(size=(n, d))
    W = rng.normal(size=(V, d)) / np.sqrt(d)
    return rng, y, W


def test_constant_is_read_out():
    rng, y, W = world()
    fit, held = y[:3000], y[3000:]
    m = bh.constant_readout(fit.T @ fit, fit.sum(0), 1e-6)
    t = held @ m
    st = bh.factor_stats(t)
    assert abs(st['mean'] - 1) < 0.01 and st['std'] < 0.12, st
    # without a shared part no vector reads a constant
    y0 = rng.normal(size=(3000, 48))
    m0 = bh.constant_readout(y0.T @ y0, y0.sum(0), 1e-6)
    assert abs((rng.normal(size=(1000, 48)) @ m0).mean()) < 0.2


def test_head_delta_moves_logits_by_the_bias():
    rng, y, W = world(seed=1)
    m = bh.constant_readout(y.T @ y, y.sum(0), 1e-6)
    ids = np.array([3, 17, 250])
    vals = np.array([4.5, -2.5, 0.7])
    Wn = W.copy()
    Wn[ids] += bh.head_delta(vals, m)
    dz = y @ Wn.T - y @ W.T
    assert np.allclose(dz[:, ids], np.outer(y @ m, vals)) and np.abs(np.delete(dz, ids, 1)).max() == 0
    assert np.abs(dz[:, ids].mean(0) - vals).max() < 0.02 * np.abs(vals).max() + 0.02


def test_kl_to_target_shrinks():
    rng, y, W = world(seed=2)
    m = bh.constant_readout(y[:3000].T @ y[:3000], y[:3000].sum(0), 1e-6)
    ids = np.arange(20)
    vals = rng.normal(size=20) * 2
    b = np.zeros(len(W)); b[ids] = vals
    Wn = W.copy(); Wn[ids] += bh.head_delta(vals, m)
    def lsm(z): return z - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)) - z.max(1, keepdims=True)
    z = y[3000:] @ W.T
    target, orig, new = lsm(z + b), lsm(z), lsm(y[3000:] @ Wn.T)
    k0 = (np.exp(target) * (target - orig)).sum(1).mean()
    k1 = (np.exp(target) * (target - new)).sum(1).mean()
    assert k1 < 0.05 * k0, (k0, k1)


def test_read_bias():
    d = tempfile.mkdtemp()
    f = os.path.join(d, 'b.json')
    json.dump({'logit_bias': {'9': 1.5, '2': -2.0}}, open(f, 'w'))
    ids, vals = bh.read_bias(f, 10, 2.0)
    assert ids.tolist() == [2, 9] and vals.tolist() == [-4.0, 3.0]
    try:
        bh.read_bias(f, 9, 1.0)
    except AssertionError:
        pass
    else:
        raise AssertionError('accepted a token id outside the vocabulary')


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
