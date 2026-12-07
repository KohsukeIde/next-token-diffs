"""Matched null for a diff file: the same diffs at the wrong contexts. Every stored position i receives the diff of a
donor position j drawn from the same decile of the source original's entropy (approximated on the stored tokens U),
i.e. the donor's tokens U_j and values d_j = lp_e - lp_b at j. The original's log-probs at i on U_j are recomputed with
the source original (one forward pass), and lp_e_new = lp_b_new + c * d_j, where the single scale c makes the mean
per-position KL(q || p_orig) equal to the true file's (bisection on c; nothing about task scores is used). The output is
an ordinary diff file (same seqs.jsonl), stamped like any other. With ctail present, the donor tail scalar
is moved and scaled by c too, and KL matching uses d~ = d - ctail. Source tail_e/tail_b are not copied: they describe
the donor context, not the newly recomputed original probabilities. ctail alone defines the moved codec.
    python -m ntdiff.file.shuffle --src runs/py/dump_X --out DIR [--seed 0]
"""
from __future__ import annotations
from typing import Any, TYPE_CHECKING
if TYPE_CHECKING:
    import torch
import argparse, json, os, shutil

import numpy as np
import torch

from ntdiff.common import R, batches, collate, hidden, load_hf
from ntdiff.file.stamp import kl_to_orig, stamp


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deciles", type=int, default=10, help="2026-11-10 (C46): number of entropy bins donors are drawn "
                   "within (10 = every earlier null; 1 = any position, ignoring the original's entropy)")
    a = p.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    src = a.src if a.src.startswith("/") else f"{R}/{a.src}"
    meta = json.load(open(os.path.join(src, "meta.json")))
    z = np.load(os.path.join(src, "labels.npz"))
    ids, le, lb, off = z["ids"], z["lp_e"], z["lp_b"], z["offset"]
    P = ids.shape[0]
    v = ids >= 0
    pb = np.where(v, np.exp(lb.astype(np.float64)), 0.0)
    ent = -(pb * np.where(v, lb.astype(np.float64), 0.0)).sum(1)
    assert a.deciles >= 1
    bins = np.minimum((np.argsort(np.argsort(ent)) * a.deciles) // P, a.deciles - 1)
    rng = np.random.default_rng(a.seed)
    donor = np.empty(P, np.int64)
    for b in range(a.deciles):
        ix = np.nonzero(bins == b)[0]
        donor[ix] = rng.permutation(ix)
    nid = ids[donor]
    dd = np.where(nid >= 0, le[donor].astype(np.float32) - lb[donor].astype(np.float32), 0.0).astype(np.float32)
    seqs = [(r["ids"], r["start"], r["id"]) for r in map(json.loads, open(os.path.join(src, "seqs.jsonl")))]
    mb = load_hf(f"{R}/models/{meta['orig']}", torch.bfloat16)
    nlb = np.zeros(ids.shape, np.float32)
    with torch.no_grad():
        for idx in batches(seqs, 16384, 0, shuffle=False):
            t, att, tm, _ = collate(seqs, idx)
            h = hidden(mb, t, att)[tm]
            rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx])
            for c in range(0, h.shape[0], 2048):
                r = rows[c:c + 2048]
                lp = (h[c:c + 2048] @ mb.lm_head.weight.t()).float().log_softmax(-1)
                g = torch.from_numpy(nid[r].astype(np.int64)).cuda().clamp_min(0)
                nlb[r] = lp.gather(1, g).cpu().numpy()
    nlb = np.where(nid >= 0, nlb, 0.0).astype(np.float32)
    ct = z["ctail"].astype(np.float32) if "ctail" in z.files else None
    target = float(kl_to_orig(ids, le, lb, ctail=ct).mean())

    def kl_at(c: Any) -> Any:
        return float(kl_to_orig(nid, nlb + c * dd, nlb, ctail=c * ct[donor] if ct is not None else None).mean())
    lo, hi = 0.0, 1.0
    while kl_at(hi) < target and hi < 64:
        hi *= 2
    achieved_hi = kl_at(hi)
    if not np.isfinite(target) or not np.isfinite(achieved_hi) or achieved_hi < target:
        raise ValueError(f"cannot match shuffled KL target {target}: KL at scale {hi} is {achieved_hi}")
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if kl_at(mid) < target else (lo, mid)
    c = (lo + hi) / 2
    out = a.out if a.out.startswith("/") else f"{R}/{a.out}"
    os.makedirs(out, exist_ok=True)
    shutil.copyfile(os.path.join(src, "seqs.jsonl"), os.path.join(out, "seqs.jsonl"))
    # Move and scale the entire codec delta, including its tail gauge.
    extra = {"ctail": (c * ct[donor]).astype(np.float32)} if ct is not None else {}
    np.savez(os.path.join(out, "labels.npz"), ids=nid.astype(np.int32), lp_e=(nlb + c * dd).astype(np.float16),
             lp_b=nlb.astype(np.float16), offset=off, **extra)
    m2 = {k: meta[k] for k in ("edit", "orig", "data", "carrier", "k", "sequences", "positions") if k in meta}
    m2.update({"null_of": src, "null": "entropy-decile position shuffle, KL-matched", "seed": a.seed, "scale": c,
               "tail": ct is not None, "kl_codec": "ctail" if ct is not None else "no_tail",
               "kl_target": target, "kl_unscaled": kl_at(1.0), "kl_final": kl_at(c)})
    json.dump(m2, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(json.dumps(m2), flush=True)
    print(json.dumps(stamp(out, force=True)), flush=True)


if __name__ == "__main__":
    main()
