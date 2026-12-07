"""How much the imitation target's tail clamp changes the target (2026-12-07, public-repository review, Codex C1-F1).

The imitation baseline (--target endpoint) puts the source's stored probabilities lp_e on the file's candidates U and
gives the rest of the vocabulary the recipient's own distribution rescaled to the source's stored tail mass tail_e. The
first version computed the recipient's mass outside U as 1 - sum_U p, clamped to at least 1e-6: where the recipient
holds less than 1e-6 outside U, the tail gets too little of the source's tail mass and the normalisation hands the
difference to the candidates. --endpoint-tail exact takes the recipient's outside mass from a masked logsumexp.
This script builds both targets for one recipient on every --every-th sequence of a file and reports, over positions:
the share with outside mass under 1e-6, the source's tail mass there, KL(exact || clamped), the total variation
between the two targets, and the largest change of one candidate's probability. Nothing is trained.
    python endpoint_tail_check.py --init DIR --file FILE --out OUT.json [--every 10]
"""
import argparse
import json
import os

import numpy as np
import torch

from common import R, batches, collate, hidden, load_hf
from ntdiff.controls.recipient_kl import outside_logmass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True)
    p.add_argument("--file", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=int, default=10)
    a = p.parse_args()
    assert torch.cuda.is_available()
    f = a.file if a.file.startswith("/") else f"{R}/{a.file}"
    seqs = [(r["ids"], r["start"], r["id"]) for r in map(json.loads, open(os.path.join(f, "seqs.jsonl")))]
    z = np.load(os.path.join(f, "labels.npz"))
    assert "tail_e" in z.files, "the file stores no tail mass"
    ids_all, lpe_all, te_all, off = z["ids"], z["lp_e"], z["tail_e"], z["offset"]
    pick = list(range(0, len(seqs), a.every))
    sub = [seqs[i] for i in pick]
    model = load_hf(a.init, torch.bfloat16)
    acc = dict(n=0, under=0, kl=0.0, tv=0.0, kl_under=0.0, tv_under=0.0, te_under=0.0)
    mx = dict(kl=0.0, tv=0.0, dp=0.0, te_under=0.0)
    lo_hist = np.zeros(13, np.int64)   # log10 of the recipient's outside mass: (-inf,-12], (-12,-11], ..., (-1,0]
    with torch.no_grad():
        for idx in batches(sub, 16384, 0, shuffle=False):
            t, att, tm, _ = collate(sub, idx)
            h = hidden(model, t, att)[tm]
            rb = np.concatenate([np.arange(off[pick[j]], off[pick[j] + 1]) for j in idx])
            assert len(rb) == h.shape[0], (len(rb), h.shape)
            for c in range(0, len(rb), 512):
                r = rb[c:c + 512]
                lz = (h[c:c + 512] @ model.lm_head.weight.t()).float().log_softmax(-1)
                ids = torch.from_numpy(ids_all[r].astype(np.int64)).cuda()
                lpe = torch.from_numpy(lpe_all[r].astype(np.float32)).cuda()
                te = torch.from_numpy(te_all[r].astype(np.float32)).cuda()
                iu, v = ids.clamp_min(0), ids >= 0
                lo = outside_logmass(lz, ids)
                pu = (lz.gather(1, iu).exp() * v.float()).sum(1).clamp(max=1 - 1e-6)
                out = []
                for tail in (lo, torch.log1p(-pu)):
                    base = lz + (te - tail)[:, None]
                    out.append(base.scatter_add(1, iu, torch.where(v, lpe - base.gather(1, iu), torch.zeros_like(lpe))).log_softmax(-1).double())
                ex, cl = out
                pe = ex.exp()
                kl = (pe * (ex - cl)).sum(1)
                tv = 0.5 * (pe - cl.exp()).abs().sum(1)
                dp = torch.where(v, (pe.gather(1, iu) - cl.exp().gather(1, iu)).abs(), torch.zeros_like(lpe, dtype=torch.float64)).max(1).values
                under = lo < np.log(1e-6)
                acc["n"] += len(r); acc["under"] += int(under.sum())
                acc["kl"] += float(kl.sum()); acc["tv"] += float(tv.sum())
                acc["kl_under"] += float(kl[under].sum()); acc["tv_under"] += float(tv[under].sum())
                acc["te_under"] += float(te[under].double().exp().sum())
                mx["kl"] = max(mx["kl"], float(kl.max())); mx["tv"] = max(mx["tv"], float(tv.max())); mx["dp"] = max(mx["dp"], float(dp.max()))
                if int(under.sum()):
                    mx["te_under"] = max(mx["te_under"], float(te[under].double().exp().max()))
                b = torch.clamp(torch.ceil(lo.double() / np.log(10.0)) + 12, 0, 12).long()
                lo_hist += torch.bincount(b, minlength=13).cpu().numpy()
    n, u = acc["n"], acc["under"]
    res = dict(init=a.init, file=f, every=a.every, positions=n, share_outside_under_1e6=u / n,
               mean_kl_exact_clamped=acc["kl"] / n, mean_tv=acc["tv"] / n, max_kl=mx["kl"], max_tv=mx["tv"],
               max_candidate_probability_change=mx["dp"],
               where_under=dict(positions=u, mean_kl=acc["kl_under"] / max(u, 1), mean_tv=acc["tv_under"] / max(u, 1),
                                mean_source_tail_mass=acc["te_under"] / max(u, 1), max_source_tail_mass=mx["te_under"]),
               log10_outside_mass_histogram=dict(edges="(-inf,-12],(-12,-11],...,(-1,0]", counts=lo_hist.tolist()))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
