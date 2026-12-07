"""A cut, decode-time version of the constant bias of an edit (2026-12-03, line S2-rotation-diff).

fit_bias.py fits ONE context-free bias b in R^V on the small model: softmax(z_orig + b) imitates the edit's
next-token predictions. A sampler can add such a bias at every decoding step (vLLM logit_bias; eval_math.py
--logit-bias), so it moves to any model with the same vocabulary with no training and no change of weights. A
dictionary of all V entries is too slow for the sampler and most entries move no probability, so this script keeps the
N entries that matter and measures what the cut costs.
  gauge:      softmax ignores a constant, so b and b - c are the same bias; a cut bias sets the dropped entries to 0,
              so c is the mean of b under the original's average next-token distribution q (q[v] = mean over
              positions of p_orig(v | x) on the training sequences): ALL tokens then average 0 under q. (The
              dropped subset's own mean is not exactly 0; what the cut costs is measured below, not assumed.)
  importance: q[v] * |exp(b[v] - c) - 1|, a proxy for how much probability the bias moves on token v (the exact
              first-order movement would use each position's own normaliser, p_x(v) * (b[v] - E_p_x[b])).
  kept:       the N most important tokens; the file holds b[v] - c for them.
On held-out sequences (fit_bias.py's split: every 20th sequence) it reports the mean KL(p_edit || softmax(z_orig + b~))
for b~ = 0, the full bias and every cut.
    python bias_trunc.py --bias DIR/bias.npy --edit p50c --data runs/gen/mixsel_p50c_rand/gen.jsonl
        --sizes 256+1024+4096 --out DIR
    -> DIR/bias_top<N>.json ({"logit_bias": {token id: value}}), DIR/report.json. Refuses to overwrite its files.
"""
import argparse
import json
import os

import numpy as np


def gauge(b, q):
    """The constant c that puts the q-weighted mean of b at 0."""
    assert b.shape == q.shape and q.min() >= 0 and q.sum() > 0
    return float((q * b).sum() / q.sum())


def importance(b, q):
    return q * np.abs(np.expm1(b - gauge(b, q)))


def select(b, q, n):
    """ids of the n most important tokens (most important first), their gauged values, and the kept share."""
    imp = importance(b, q)
    assert 0 < n <= len(b)
    order = np.argsort(-imp, kind="stable")[:n]
    total = imp.sum()
    assert total > 0, "a bias that moves no probability"
    return order, (b - gauge(b, q))[order], float(imp[order].sum() / total)


def cut_vector(b, q, n):
    """The cut bias as a dense vector (0 on dropped tokens)."""
    ids, vals, share = select(b, q, n)
    out = np.zeros_like(b)
    out[ids] = vals
    return out, ids, vals, share


def write_bias(path, ids, vals):
    assert not os.path.exists(path), path
    with open(path, "w") as f:
        json.dump({"logit_bias": {str(int(i)): float(v) for i, v in zip(ids, vals)}}, f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bias", required=True)
    p.add_argument("--edit", required=True)
    p.add_argument("--orig", default="base")
    p.add_argument("--data", required=True, help="'+'-separated gen.jsonl files (the carrier fit_bias.py used)")
    p.add_argument("--sizes", required=True, help="'+'-separated numbers of kept tokens")
    p.add_argument("--held-every", type=int, default=20)
    p.add_argument("--mb-tok", type=int, default=16384)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--q-positions", type=int, default=2000000, help="training positions used for q")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import torch
    from common import R, batches, collate, hidden, load_hf, load_seqs
    assert torch.cuda.is_available(), "CUDA not available"
    sizes = [int(x) for x in a.sizes.split("+")]
    os.makedirs(a.out, exist_ok=True)
    rep_path = os.path.join(a.out, "report.json")
    assert not os.path.exists(rep_path), rep_path
    for n in sizes:
        assert not os.path.exists(os.path.join(a.out, f"bias_top{n}.json"))
    b = np.load(a.bias).astype(np.float64)
    assert b.ndim == 1, f"one constant bias expected, got {b.shape}"
    seqs = []
    for d in a.data.split("+"):
        seqs += load_seqs(d if d.startswith("/") else f"{R}/{d}")
    held = [s for i, s in enumerate(seqs) if i % a.held_every == 0]
    tr = [s for i, s in enumerate(seqs) if i % a.held_every != 0]
    me = load_hf(f"{R}/models/{a.edit}", torch.bfloat16)
    mo = load_hf(f"{R}/models/{a.orig}", torch.bfloat16)
    We, Wo = me.lm_head.weight, mo.lm_head.weight
    assert Wo.shape[0] == b.shape[0], (Wo.shape, b.shape)
    # q: the original's average next-token distribution on training positions
    qsum, npos = torch.zeros(b.shape[0], dtype=torch.float64, device="cuda"), 0
    with torch.no_grad():
        for idx in batches(tr, a.mb_tok, 0, shuffle=False):
            ids, att, tm, _ = collate(tr, idx)
            ho = hidden(mo, ids.cuda(), att.cuda())[tm.cuda()]
            for c in range(0, ho.shape[0], a.chunk):
                qsum += (ho[c:c + a.chunk] @ Wo.t()).float().softmax(-1).double().sum(0)
            npos += ho.shape[0]
            if npos >= a.q_positions:
                break
    q = (qsum / npos).cpu().numpy()
    assert abs(q.sum() - 1) < 1e-3, q.sum()
    c = gauge(b, q)
    cands = {"zero": np.zeros_like(b), "full": b - c}
    cuts = {}
    for n in sizes:
        vec, ids, vals, share = cut_vector(b, q, n)
        cands[f"top{n}"] = vec
        cuts[n] = (ids, vals, share)
    names = list(cands)
    B = torch.tensor(np.stack([cands[k] for k in names]), dtype=torch.float32, device="cuda")
    tot, hpos = torch.zeros(len(names), dtype=torch.float64, device="cuda"), 0
    with torch.no_grad():
        for idx in batches(held, a.mb_tok, 0, shuffle=False):
            ids, att, tm, _ = collate(held, idx)
            ids, att, tm = ids.cuda(), att.cuda(), tm.cuda()
            he, ho = hidden(me, ids, att)[tm], hidden(mo, ids, att)[tm]
            for s in range(0, he.shape[0], a.chunk):
                le = (he[s:s + a.chunk] @ We.t()).float().log_softmax(-1)
                zo = (ho[s:s + a.chunk] @ Wo.t()).float()
                pe = le.exp()
                for j in range(len(names)):
                    tot[j] += (pe * (le - (zo + B[j]).log_softmax(-1))).sum().double()
            hpos += he.shape[0]
    kl = {k: float(tot[j] / hpos) for j, k in enumerate(names)}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{R}/models/{a.orig}")
    rep = {"args": vars(a), "vocab": int(b.shape[0]), "q_positions": int(npos), "held_positions": int(hpos),
           "held_sequences": len(held), "gauge": c, "held_kl_edit_to": kl, "cuts": {}}
    for n in sizes:
        ids, vals, share = cuts[n]
        write_bias(os.path.join(a.out, f"bias_top{n}.json"), ids, vals)
        rep["cuts"][str(n)] = {"kept_importance_share": share, "min_abs_value": float(np.abs(vals).min()),
                               "raised": int((vals > 0).sum()), "lowered": int((vals < 0).sum()),
                               "first_40": [(tok.decode([int(i)]), round(float(v), 3), float(q[int(i)])) for i, v in zip(ids[:40], vals[:40])]}
        print(f"top{n}: kept share {share:.4f}, held KL {kl[f'top{n}']:.5f}", flush=True)
    print("held KL zero", round(kl["zero"], 5), "full", round(kl["full"], 5), "gauge", round(c, 4), flush=True)
    with open(rep_path, "w") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
