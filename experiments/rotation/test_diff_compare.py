"""Synthetic checks of diff_compare.compare (local, numpy only)."""
def main(argv=None):
    import sys
    if argv is None:
        argv = sys.argv[1:]
    import numpy as np
    import diff_compare as m

    rng = np.random.default_rng(0)
    N, S, V = 6000, 12, 500
    ids = np.stack([rng.choice(V, S, replace=False) for _ in range(N)]).astype(np.int64)
    logit = rng.normal(size=(N, S)); lp_b = (logit - np.log(np.exp(logit).sum(1, keepdims=True)) - 0.2).astype(np.float32)
    d = rng.normal(size=(N, S)) * (rng.random((N, 1)) < 0.2) * 1.5 + rng.normal(size=(N, S)) * 0.05
    off = np.array([0, N])
    A = dict(ids=ids, lp_b=lp_b, lp_e=(lp_b + d).astype(np.float32), offset=off)
    # b = the same change in another slot order, with two slots replaced by tokens a does not store
    perm = np.stack([rng.permutation(S) for _ in range(N)])
    ids_b = np.take_along_axis(ids, perm, 1).copy(); lpb_b = np.take_along_axis(lp_b, perm, 1).copy(); d_b = np.take_along_axis(d, perm, 1).copy()
    ids_b[:, :2] = V + rng.integers(0, 50, size=(N, 2)) * 2 + np.array([0, 1])
    B = dict(ids=ids_b, lp_b=lpb_b, lp_e=(lpb_b + d_b).astype(np.float32), offset=off)
    r = m.compare(A, B, chunk=1000)
    assert r['mean_shared_slots'] == S - 2 and r['max_base_logprob_gap_on_shared_slots'] < 1e-6, r
    assert r['r_weighted'] > 0.999 and r['r_centred'] > 0.999 and r['size_spearman'] > 0.99 and r['top_sign_agree'] > 0.99, r
    # an unrelated change of the same size: correlations near 0, sign agreement near one half
    d2 = rng.normal(size=(N, S)) * (rng.random((N, 1)) < 0.2) * 1.5 + rng.normal(size=(N, S)) * 0.05
    C = dict(ids=ids, lp_b=lp_b, lp_e=(lp_b + d2).astype(np.float32), offset=off)
    r2 = m.compare(A, C, chunk=1000)
    assert abs(r2['r_centred']) < 0.05 and abs(r2['r_centred_strong']) < 0.1 and 0.4 < r2['top_sign_agree'] < 0.6, r2
    # a uniform shift at every position changes r_weighted and not r_centred
    shift = rng.normal(size=(N, 1)) * 2
    D = dict(ids=ids, lp_b=lp_b, lp_e=(lp_b + d + shift).astype(np.float32), offset=off)
    r3 = m.compare(A, D, chunk=1000)
    assert r3['r_centred'] > 0.999 and r3['r_weighted'] < 0.9, r3
    # the reversed change: correlation -1
    E = dict(ids=ids, lp_b=lp_b, lp_e=(lp_b - d).astype(np.float32), offset=off)
    r4 = m.compare(A, E, chunk=1000)
    assert r4['r_centred'] < -0.999 and r4['top_sign_agree'] < 0.01, r4
    print('TEST PASSED')


if __name__ == "__main__":
    main()
