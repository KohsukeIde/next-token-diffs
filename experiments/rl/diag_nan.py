"""Where does a recipient's gradient go non-finite? (2026-11-11, C59: both Qwen2.5-7B students of dumpT_dtc, relative and
endpoint, logged a NaN gradient at step 13 with a finite loss, the 14B on the same file did not.) At the init weights,
for every microbatch of the carrier in consume.py's order (common.batches, --mb-tok, --seed): forward in bf16, the
next-token cross-entropy on the target positions, backward; record the microbatches whose hidden states, loss or
gradient are not finite, with their sequence ids and lengths, and the largest |hidden| per microbatch. Nothing is
trained (gradients are dropped after each microbatch).
    python diag_nan.py --init DIR --data GEN.jsonl --mb-tok 4096 --seed 0 --out FILE.json [--limit N]
2026-11-11 r2: --only i+j+k rescans just those microbatches, under --attn (sdpa | eager), --dtype (bf16 | fp32) and
--ckpt (1 = gradient checkpointing as in training, 0 = none), to find which operation makes the gradient non-finite.
"""
import argparse
import json
import math
import os

import torch

from common import batches, collate, hidden, load_hf, load_seqs, register_sdpa32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--mb-tok", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager", "sdpa32"])
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--ckpt", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    seqs = load_seqs(a.data)
    from transformers import AutoModelForCausalLM
    if a.attn == "sdpa32":
        register_sdpa32()
    model = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float32,
                                                 attn_implementation=a.attn).cuda()
    model.train(True)
    if a.ckpt:
        model.gradient_checkpointing_enable()
    only = {int(x) for x in a.only.split("+")} if a.only else None
    W = model.lm_head.weight
    order = batches(seqs, a.mb_tok, a.seed)
    bad, hmax = [], []
    for bi, idx in enumerate(order):
        if a.limit and bi >= a.limit:
            break
        if only is not None and bi not in only:
            continue
        ids, att, tm, lab = collate(seqs, idx)
        h = hidden(model, ids, att)
        hm = float(h.detach().float().abs().max())
        hfin = bool(torch.isfinite(h.detach()).all())
        ht = h[tm]
        loss = 0.0
        for c in range(0, ht.shape[0], 512):
            lg = (ht[c:c + 512] @ W.t()).float()
            loss = loss + torch.nn.functional.cross_entropy(lg, lab[tm][c:c + 512], reduction="sum")
        loss = loss / ht.shape[0]
        lfin = math.isfinite(float(loss.detach()))
        loss.backward()
        gfin = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
        model.zero_grad(set_to_none=True)
        hmax.append(hm)
        if not (hfin and lfin and gfin):
            bad.append({"microbatch": bi, "hidden_finite": hfin, "loss_finite": lfin, "grad_finite": gfin,
                        "hidden_absmax": hm, "seq_ids": [seqs[i][2] for i in idx], "lens": [len(seqs[i][0]) for i in idx]})
            print(json.dumps(bad[-1]), flush=True)
        if bi % 100 == 0:
            print("microbatch", bi, "of", len(order), "hidden absmax", hm, "bad", len(bad), flush=True)
    res = {"init": a.init, "data": a.data, "attn": a.attn, "dtype": a.dtype, "ckpt": a.ckpt, "only": a.only,
           "microbatches": len(hmax), "bad": bad,
           "hidden_absmax_max": max(hmax), "hidden_absmax_median": sorted(hmax)[len(hmax) // 2]}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "bad"}), "bad", len(bad), flush=True)


if __name__ == "__main__":
    main()
