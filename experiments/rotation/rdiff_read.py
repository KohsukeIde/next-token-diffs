"""Read a rotation diff beside the next-token diff of the same edit on the same text (2026-12-03, line S2-rotation-diff).
Usage: python rdiff_read.py --rdiff DIR --file DIFF_DIR --tok MODEL_DIR --out DIR [--top 40] [--context 48]

Both files record one edit on one text. The rotation diff (rdiff_write.py / rdiff2_write.py) stores, per token position
and layer, the coefficients gamma of the edit's change of the hidden state along its top directions; the next-token diff
stores, per position, the two models' log-probabilities on up to 40 next tokens. Position p of a sequence has the hidden
state after reading token p and the prediction of token p + 1 (label row p - (start - 1)), so the two can be compared
position by position, with no model:
  * per layer: Pearson and Spearman correlation between |gamma_1| (the first direction's coefficient) and the size of
    the next-token change, KL(edited || original) over the stored tokens and the two tails; the mean KL in each decile
    of |gamma_1|; the share of the summed KL that falls on the top 1%, 5%, 10% of positions by |gamma_1|, and the same
    for positions drawn at random;
  * the --top positions with the largest |gamma_1|: the text before them, the token the original and the edited model
    rank first there, and the positions' KL;
  * which current tokens carry most of sum |gamma_1|.
Writes DIR/read.json; numpy and the tokenizer only. Undefined correlations and zero-KL concentration fractions are
JSON null; zero total |gamma_1| gives an empty current_token_share list.
"""
import argparse
import json
import os
import numpy as np


def kl_rows(ids, lp_b, lp_e, mode='legacy'):
    """Stored-slot plus reconstructed-tail diagnostic.

    legacy preserves historical numbers. normalized-v1 renormalizes each
    reconstructed partition after fp16 rounding; it cannot recover lost tail
    precision or the original full-vocabulary KL.
    """
    if mode not in ('legacy', 'normalized-v1'):
        raise ValueError('unknown KL mode: ' + str(mode))
    valid = ids >= 0
    pe = np.where(valid, np.exp(lp_e.astype(np.float64)), 0.0)
    pb = np.where(valid, np.exp(lp_b.astype(np.float64)), 0.0)
    te = np.clip(1.0 - pe.sum(1), 1e-9, 1.0)
    tb = np.clip(1.0 - pb.sum(1), 1e-9, 1.0)
    if mode == 'normalized-v1':
        le = np.column_stack([np.where(valid, lp_e.astype(np.float64), -np.inf), np.log(te)])
        lb = np.column_stack([np.where(valid, lp_b.astype(np.float64), -np.inf), np.log(tb)])
        le -= np.logaddexp.reduce(le, axis=1, keepdims=True)
        lb -= np.logaddexp.reduce(lb, axis=1, keepdims=True)
        pe = np.exp(le)
        difference = np.zeros_like(le)
        np.subtract(le, lb, out=difference, where=pe > 0)
        return (pe * difference).sum(1)
    core = np.where(valid, pe * (lp_e.astype(np.float64) - lp_b.astype(np.float64)), 0.0).sum(1)
    return core + te * (np.log(te) - np.log(tb))


def rank(x):
    """Average ranks for tied values, as required by Spearman correlation."""
    order = np.argsort(x, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(x[order]) != 0) + 1]
    ends = np.r_[starts[1:], len(x)]
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.repeat((starts + ends - 1) / 2, ends - starts)
    return r


def align(seqs, rd_offset, rd_seq_index, lab_offset):
    """For every position that has both a gamma row and a label row: (gamma row, label row, sequence, position)."""
    g, l, s, p = [], [], [], []
    for k, i in enumerate(rd_seq_index):
        ids, start = seqs[i]
        n = len(ids)
        rows = int(rd_offset[k + 1] - rd_offset[k])           # a writer's token cap cuts its last sequence short
        assert 0 < rows <= n, 'rotation diff rows exceed the sequence'
        assert rows == n or k == len(rd_seq_index) - 1, 'only the last sequence may be cut'
        assert lab_offset[i + 1] - lab_offset[i] == n - start, 'label rows do not match the sequence'
        pos = np.arange(start - 1, min(rows, n - 1))
        g.append(rd_offset[k] + pos)
        l.append(lab_offset[i] + (pos - (start - 1)))
        s.append(np.full(len(pos), i))
        p.append(pos)
    return [np.concatenate(x) for x in (g, l, s, p)]


def compare(a, kl, seed=0):
    assert a.shape == kl.shape and len(a) > 100
    order = np.argsort(-a, kind='stable')
    total = float(kl.sum())
    rng = np.random.default_rng(seed)
    # Constant inputs have no correlation; zero KL mass has no concentration
    # fraction. Keep these undefined diagnostics as JSON null, including for
    # valid zero-control records, while preserving ordinary legacy numbers.
    constant = np.ptp(a) == 0 or np.ptp(kl) == 0
    out = dict(positions=int(len(a)), pearson=None if constant else float(np.corrcoef(a, kl)[0, 1]),
               spearman=None if constant else float(np.corrcoef(rank(a), rank(kl))[0, 1]),
               kl_mean=float(kl.mean()), share={}, random_share={})
    for f in (0.01, 0.05, 0.10):
        k = max(1, int(round(f * len(a))))
        out['share']['%g' % f] = float(kl[order[:k]].sum() / total) if total else None
        out['random_share']['%g' % f] = float(kl[rng.permutation(len(a))[:k]].sum() / total) if total else None
    dec = np.array_split(order[::-1], 10)                    # deciles of |gamma|, lowest first
    out['kl_by_decile'] = [float(kl[d].mean()) for d in dec]
    out['gamma_by_decile'] = [float(a[d].mean()) for d in dec]
    return out


def main():
    p = argparse.ArgumentParser()
    for key in ('rdiff', 'file', 'tok', 'out'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--top', type=int, default=40)
    p.add_argument('--context', type=int, default=48)
    p.add_argument('--kl-mode', choices=('legacy', 'normalized-v1'), default='legacy',
                   help='legacy preserves historical diagnostics; normalized-v1 normalizes the reconstructed partition')
    a = p.parse_args()
    rd = np.load(os.path.join(a.rdiff, 'rdiff.npz'))
    with open(os.path.join(a.file, 'seqs.jsonl')) as f:
        seqs = [(r['ids'], r['start']) for r in map(json.loads, f)]
    with np.load(os.path.join(a.file, 'labels.npz')) as z:
        ids, lp_b, lp_e, lab_offset = z['ids'], z['lp_b'], z['lp_e'], z['offset']
    g_rows, l_rows, s_of, p_of = align(seqs, rd['offset'], rd['seq_index'], lab_offset)
    kl = kl_rows(ids[l_rows], lp_b[l_rows], lp_e[l_rows], mode=a.kl_mode)
    assert np.isfinite(kl).all()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    report = dict(rdiff=a.rdiff, file=a.file, positions=int(len(kl)), kl_mode=a.kl_mode, layers={})
    for layer in [int(x) for x in rd['layers']]:
        gam = np.abs(rd['gamma_%d' % layer][g_rows, 0].astype(np.float64))
        item = compare(gam, kl)
        top = np.argsort(-gam, kind='stable')[:a.top]
        rows = []
        for j in top:
            i, pos = int(s_of[j]), int(p_of[j])
            seq = seqs[i][0]
            lr = int(l_rows[j])
            v = ids[lr] >= 0
            best_b = int(ids[lr][v][np.argmax(lp_b[lr][v])])
            best_e = int(ids[lr][v][np.argmax(lp_e[lr][v])])
            rows.append(dict(seq=i, pos=pos, gamma=float(gam[j]), kl=float(kl[j]),
                             before=tok.decode(seq[max(0, pos - a.context):pos + 1]), next_in_text=tok.decode([seq[pos + 1]]),
                             original_top=tok.decode([best_b]), edited_top=tok.decode([best_e])))
        item['top_positions'] = rows
        cur = np.array([seqs[int(s)][0][int(q)] for s, q in zip(s_of, p_of)])
        mass = {}
        for t, x in zip(cur.tolist(), gam.tolist()):
            mass[t] = mass.get(t, 0.0) + x
        tot = float(gam.sum())
        item['current_token_share'] = ([(tok.decode([t]), round(m / tot, 4))
                                       for t, m in sorted(mass.items(), key=lambda kv: -kv[1])[:25]] if tot else [])
        report['layers'][str(layer)] = item
        correlations = 'pearson %s spearman %s' % tuple('n/a' if item[k] is None else '%.3f' % item[k]
                                                       for k in ('pearson', 'spearman'))
        print('layer', layer, correlations, 'KL share of top 1/5/10%% by |gamma|:',
              {k: None if v is None else round(v, 3) for k, v in item['share'].items()}, 'random:',
              {k: None if v is None else round(v, 3) for k, v in item['random_share'].items()}, flush=True)
        print('  mean KL by |gamma| decile:', [round(x, 4) for x in item['kl_by_decile']], flush=True)
        for r in rows[:8]:
            print('  gamma %.2f kl %.3f | ...%s || next %r | original %r -> edited %r' % (r['gamma'], r['kl'], r['before'][-110:].replace('\n', ' '), r['next_in_text'], r['original_top'], r['edited_top']), flush=True)
        print('  current tokens:', item['current_token_share'][:14], flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'read.json'), 'w') as f:
        json.dump(report, f, indent=1, ensure_ascii=False, allow_nan=False)


if __name__ == '__main__':
    main()
