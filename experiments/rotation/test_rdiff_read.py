# Local test of rdiff_read.py's pure functions (numpy only). /usr/bin/python3 test_rdiff_read.py
def main(argv=None):
    import sys
    if argv is None:
        argv = sys.argv[1:]
    import numpy as np
    import rdiff_read as m

    # kl_rows against a direct computation on a full small vocabulary
    rng = np.random.default_rng(0)
    V, N = 12, 50
    lb = rng.standard_normal((N, V)); le = lb + 0.5 * rng.standard_normal((N, V))
    lb -= np.log(np.exp(lb).sum(1, keepdims=True)); le -= np.log(np.exp(le).sum(1, keepdims=True))
    ids = np.tile(np.arange(V), (N, 1))
    full = (np.exp(le) * (le - lb)).sum(1)
    assert np.allclose(m.kl_rows(ids, lb, le), full, atol=1e-6)
    # with only 8 stored slots and the rest as one tail bucket, KL is a lower bound (log-sum inequality) and non-negative
    keep = np.argsort(-le, axis=1)[:, :8]
    ids8 = np.take_along_axis(ids, keep, 1); part = m.kl_rows(ids8, np.take_along_axis(lb, keep, 1), np.take_along_axis(le, keep, 1))
    assert np.all(part <= full + 1e-9) and np.all(part >= -1e-9)
    # empty slots are ignored
    ids_e = ids8.copy(); ids_e[:, -1] = -1
    assert np.isfinite(m.kl_rows(ids_e, np.take_along_axis(lb, keep, 1), np.take_along_axis(le, keep, 1))).all()

    # align: sequence 0 has 6 tokens and start 2 (positions 1..4 have labels), sequence 2 has 5 tokens and start 1 (positions 0..3)
    seqs = [([1, 2, 3, 4, 5, 6], 2), ([9, 9, 9], 1), ([7, 8, 9, 10, 11], 1)]
    lab_offset = np.array([0, 4, 6, 10])              # rows per sequence: len - start = 4, 2, 4
    rd_seq_index = np.array([0, 2]); rd_offset = np.array([0, 6, 11])
    g, l, s, p = m.align(seqs, rd_offset, rd_seq_index, lab_offset)
    assert g.tolist() == [1, 2, 3, 4, 6, 7, 8, 9] and l.tolist() == [0, 1, 2, 3, 6, 7, 8, 9]
    assert s.tolist() == [0, 0, 0, 0, 2, 2, 2, 2] and p.tolist() == [1, 2, 3, 4, 0, 1, 2, 3]
    # a writer's cap cut the last sequence after 3 of its 5 tokens: positions 0..2 remain
    g, l, s, p = m.align(seqs, np.array([0, 6, 9]), rd_seq_index, lab_offset)
    assert g.tolist() == [1, 2, 3, 4, 6, 7, 8] and l.tolist() == [0, 1, 2, 3, 6, 7, 8] and p.tolist() == [1, 2, 3, 4, 0, 1, 2]

    # compare: a planted monotone relation gives spearman 1 and all the mass in the top positions
    a = np.arange(1000, dtype=float); kl = np.where(a >= 990, 1.0, 0.0)
    c = m.compare(a, kl)
    assert c['share']['0.01'] == 1.0 and c['random_share']['0.01'] < 0.2 and c['kl_by_decile'][-1] > c['kl_by_decile'][0]
    assert abs(m.compare(a, a ** 3)['spearman'] - 1) < 1e-9
    print('TEST PASSED')


if __name__ == "__main__":
    main()
