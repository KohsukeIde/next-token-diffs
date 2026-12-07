"""Tests of bias_trunc.py's pure functions (local /usr/bin/python3, numpy only; run as a script)."""
import json
import os
import tempfile

import numpy as np

import bias_trunc as bt


def test_gauge_invariance():
    rng = np.random.default_rng(0)
    b = rng.normal(size=500)
    q = rng.dirichlet(np.ones(500))
    ids0, vals0, share0 = bt.select(b, q, 50)
    ids1, vals1, share1 = bt.select(b + 3.7, q, 50)      # the same bias under softmax
    assert np.array_equal(ids0, ids1) and np.allclose(vals0, vals1) and abs(share0 - share1) < 1e-12
    assert abs((q * (b - bt.gauge(b, q))).sum()) < 1e-12


def test_planted_tokens_first():
    V = 1000
    q = np.full(V, 1.0 / V)
    b = np.zeros(V)
    b[[7, 99, 500]] = [4.0, -3.0, 2.0]
    ids, vals, share = bt.select(b, q, 3)
    assert set(ids.tolist()) == {7, 99, 500} and ids[0] == 7
    c = bt.gauge(b, q)
    assert np.allclose(vals, b[ids] - c)
    assert share > 0.9          # the 997 untouched tokens carry only the small gauge shift


def test_probability_weighting():
    # a large bias on a token the model never predicts matters less than a small one on a frequent token
    q = np.array([0.6, 0.399999, 1e-6])
    b = np.array([0.5, 0.0, 6.0])
    ids, _, _ = bt.select(b, q, 1)
    assert ids[0] == 0


def test_full_cut_is_the_bias():
    rng = np.random.default_rng(1)
    b = rng.normal(size=64)
    q = rng.dirichlet(np.ones(64))
    vec, ids, vals, share = bt.cut_vector(b, q, 64)
    assert np.allclose(vec, b - bt.gauge(b, q)) and abs(share - 1) < 1e-12
    vec8, ids8, _, share8 = bt.cut_vector(b, q, 8)
    assert (vec8 != 0).sum() == 8 and share8 < 1 and np.allclose(vec8[ids8], (b - bt.gauge(b, q))[ids8])


def test_file_format():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "bias_top2.json")
    bt.write_bias(path, np.array([5, 9]), np.array([1.5, -2.0]))
    r = json.load(open(path))
    assert set(r) == {"logit_bias"} and r["logit_bias"] == {"5": 1.5, "9": -2.0}
    try:
        bt.write_bias(path, np.array([1]), np.array([1.0]))
    except AssertionError:
        pass
    else:
        raise AssertionError("overwrote a bias file")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
