"""Does the loop file hold an anti-copy rule that a context-free bias cannot express? (2026-11-11, after C55: under every
bias the 2B's remaining loss is verbatim repetition, under the file it is gone.) For every target position p of a
diff file's carrier (row j of sequence i predicts ids[st + j]), the copy token c(p) is the token that followed the most
recent earlier occurrence of the context's last 4 tokens; the match length L is how far that earlier occurrence agrees
backwards (capped at 64). Per file, over positions with a copy token inside the stored support U: the share of such
positions, how often the text itself continues the copy, and the stored change d(c) = (lp_e - lp_b)(c) - ctail (the
tail-1 convention consume.py trains on), next to d of the original's top non-copy token, bucketed by L and by the
original's probability of c. Files share nothing but the format; a bias file's d(c) is its bin's bias for c, so the
same table shows what the context-free imitations do to the copy token. CPU only; nothing is trained.
    python analysis_copy.py --files A+B+... --out FILE.json
"""
import argparse
import json
import os

import numpy as np

from common import R

LB = [(4, 7), (8, 15), (16, 31), (32, 64)]
PB = [(0.0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.01)]


def copy_tokens(ids, st):
    """c[p], L[p] for p = st - 1 .. n - 2 (c = -1 where the last 4 tokens never occurred before)."""
    n = len(ids)
    last = {}
    c = np.full(n, -1, np.int64)
    L = np.zeros(n, np.int64)
    for p in range(3, n - 1):
        key = (ids[p - 3], ids[p - 2], ids[p - 1], ids[p])
        q = last.get(key)
        if q is not None:
            c[p] = ids[q + 1]
            m = 4
            while m < 64 and q - m >= 0 and ids[q - m] == ids[p - m]:
                m += 1
            L[p] = m
        last[key] = p
    return c[st - 1:n - 1], L[st - 1:n - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for f in a.files.split("+"):
        f = f if f.startswith("/") else f"{R}/{f}"
        z = np.load(os.path.join(f, "labels.npz"))
        U, off = z["ids"], z["offset"]
        d = z["lp_e"].astype(np.float32) - z["lp_b"].astype(np.float32) - z["ctail"].astype(np.float32)[:, None]
        pb = np.exp(z["lp_b"].astype(np.float32))
        seqs = [json.loads(l) for l in open(os.path.join(f, "seqs.jsonl"))]
        assert len(seqs) + 1 == len(off), (len(seqs), len(off))
        C, LL, NX = [], [], []
        for i, s in enumerate(seqs):
            ids, st = s["ids"], s["start"]
            assert off[i + 1] - off[i] == len(ids) - st, (f, i)
            c, L = copy_tokens(ids, st)
            C.append(c); LL.append(L); NX.append(np.asarray(ids[st:], np.int64))
        C, LL, NX = np.concatenate(C), np.concatenate(LL), np.concatenate(NX)
        P = len(C)
        hit = (U == C[:, None]) & (C[:, None] >= 0)
        inU = hit.any(1)
        k = hit.argmax(1)
        rows = np.nonzero(inU)[0]
        dc = d[rows, k[rows]]
        pc = pb[rows, k[rows]]
        pbn = np.where(hit[rows] | (U[rows] < 0), -1.0, pb[rows])  # the original's top non-copy token on U
        j2 = pbn.argmax(1)
        dn = d[rows, j2]
        follows = NX[rows] == C[rows]
        out = {"positions": int(P), "with_copy_token": float((C >= 0).mean()), "copy_in_U": float(inU.mean()),
               "text_continues_copy": float(follows.mean()), "d_copy_mean": float(dc.mean()),
               "d_top_noncopy_mean": float(dn.mean()), "by_L": {}, "by_p_copy": {}}
        for lo, hi in LB:
            m = (LL[rows] >= lo) & (LL[rows] <= hi)
            if m.any():
                out["by_L"][f"{lo}-{hi}"] = {"n": int(m.sum()), "share_of_positions": float(m.sum() / P),
                                             "p_copy": float(pc[m].mean()), "follows": float(follows[m].mean()),
                                             "d_copy": float(dc[m].mean()), "d_copy_p10": float(np.percentile(dc[m], 10)),
                                             "d_top_noncopy": float(dn[m].mean())}
        for lo, hi in PB:
            m = (pc >= lo) & (pc < hi)
            if m.any():
                out["by_p_copy"][f"{lo}-{min(hi, 1.0)}"] = {"n": int(m.sum()), "d_copy": float(dc[m].mean()),
                                                           "d_top_noncopy": float(dn[m].mean())}
        # 2026-11-11 r2: (i) at equal confidence (the original's p(c) >= 0.99), d(c) - d(top non-copy) by L; (ii) the
        # control "lower the argmax where sure" without a repetition: positions with no copy token in U, the
        # original's top-1 vs top-2 token on U, by the top-1 probability
        sure = pc >= 0.99
        out["sure_by_L"] = {}
        for lo, hi in LB:
            m = sure & (LL[rows] >= lo) & (LL[rows] <= hi)
            if m.any():
                out["sure_by_L"][f"{lo}-{hi}"] = {"n": int(m.sum()), "d_copy": float(dc[m].mean()),
                                                  "d_top_noncopy": float(dn[m].mean())}
        ctrl = np.nonzero(~inU)[0]
        pv = np.where(U[ctrl] < 0, -1.0, pb[ctrl])
        o2 = np.argsort(-pv, 1)[:, :2]
        p1 = pv[np.arange(len(ctrl)), o2[:, 0]]
        d1 = d[ctrl, o2[:, 0]]
        d2 = d[ctrl, o2[:, 1]]
        out["nocopy_by_p_top"] = {}
        for lo, hi in PB:
            m = (p1 >= lo) & (p1 < hi)
            if m.any():
                out["nocopy_by_p_top"][f"{lo}-{min(hi, 1.0)}"] = {"n": int(m.sum()), "d_top": float(d1[m].mean()),
                                                                 "d_second": float(d2[m].mean())}
        res[os.path.basename(f)] = out
        print(os.path.basename(f), json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
