"""The best constant logit bias for an edit (2026-11-04, owner-forwarded review: "full diff vs best constant bias";
Rethinking Neural Thickets). On a calibration carrier (the edit's own file text; no evaluation prompt, no fact list),
find b in R^V minimising the mean over target positions of KL(p_edit(.|x) || softmax(z_orig(x) + b)), i.e. the one
context-free token preference that best imitates the edit. The objective is convex in b; stochastic Adam on
microbatches of the carrier, both models frozen in bf16, logits in fp32. Reports the KL of the original and of
original + b to the edit on held-out carrier sequences.
    python -m ntdiff.describe.bias --edit memit_rk1_A --data runs/py/rk_half/gen.jsonl+runs/py/rk_raw/gen.jsonl --out DIR
        -> DIR/bias.npy (fp32 [V]), DIR/report.json
2026-11-11 (C53, external ver9 review, its experiment 2: how coarse can the description of a fix be?): --bins B fits
one bias per bin of the original's next-token entropy (full softmax, nats): b in R^{B x V}, a position in bin k gets
softmax(z_orig(x) + b_k). Bin edges are the B-quantiles of the entropy over the training positions (DIR/edges.npy,
[B - 1]); bias.npy is then [B, V]. --bins 1 is the constant bias above.
2026-11-11 (C57, after C55: under every bias the 2B keeps repeating itself verbatim): --tok-rule copy|argmax adds one
scalar per (bin, bucket) on ONE context-chosen token (code/tokrule.py): the copy token (what would continue a
repetition; buckets by match length) or the original's argmax (buckets by its probability), fitted jointly with b;
DIR/gamma.npy [B, 4]. --no-b keeps b = 0 (the token rule alone).
"""
from __future__ import annotations
from typing import Any, TYPE_CHECKING
if TYPE_CHECKING:
    import torch
import argparse, json, os

import numpy as np
import torch

from ntdiff.common import R, batches, collate, hidden, load_hf, load_seqs
from ntdiff.describe import copy_rule as tokrule


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--edit", required=True)
    p.add_argument("--orig", default="base")
    p.add_argument("--data", required=True, help="'+'-separated gen.jsonl files (the edit's carrier)")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--mb-tok", type=int, default=16384)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--held-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bins", type=int, default=1)
    p.add_argument("--edges", default="", help="2026-11-11 (C55): '+'-separated entropy edges in nats instead of the "
                   "--bins quantiles (sets bins = number of edges + 1)")
    p.add_argument("--tok-rule", default="", choices=["", "copy", "argmax"])
    p.add_argument("--no-b", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert a.tok_rule or not a.no_b, "--no-b needs --tok-rule"
    assert torch.cuda.is_available(), "CUDA not available"
    torch.manual_seed(a.seed)
    seqs = []
    for d in a.data.split("+"):
        seqs += load_seqs(d if d.startswith("/") else f"{R}/{d}")
    held = [s for i, s in enumerate(seqs) if i % a.held_every == 0]
    tr = [s for i, s in enumerate(seqs) if i % a.held_every != 0]
    me = load_hf(f"{R}/models/{a.edit}", torch.bfloat16)
    mo = load_hf(f"{R}/models/{a.orig}", torch.bfloat16)
    We, Wo = me.lm_head.weight, mo.lm_head.weight
    V = Wo.shape[0]
    assert a.bins >= 1
    b = torch.zeros(a.bins, V, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([b], lr=a.lr)

    def entropy(zo: Any) -> Any:
        lo = zo.log_softmax(-1)
        return -(lo.exp() * lo).sum(-1)

    edges = torch.zeros(0, device="cuda")
    if a.edges:
        edges = torch.tensor([float(x) for x in a.edges.split("+")], device="cuda")
        assert bool((edges[1:] > edges[:-1]).all()), "edges must increase"
        a.bins = len(edges) + 1
        b = torch.zeros(a.bins, V, device="cuda", requires_grad=True)
        opt = torch.optim.Adam([b], lr=a.lr)
        print("given entropy edges", edges.tolist(), flush=True)
    elif a.bins > 1:
        ents = []
        with torch.no_grad():
            for idx in batches(tr, a.mb_tok, 0, shuffle=False):
                ids, att, tm, _ = collate(tr, idx)
                ho = hidden(mo, ids, att)[tm]
                for c in range(0, ho.shape[0], a.chunk):
                    ents.append(entropy((ho[c:c + a.chunk] @ Wo.t()).float()).cpu())
        ents = torch.cat(ents)
        sub = ents[torch.randperm(len(ents), generator=torch.Generator().manual_seed(0))[:2 ** 23]]   # quantile() size cap
        edges = torch.quantile(sub, torch.arange(1, a.bins, dtype=sub.dtype) / a.bins).cuda()
        print("entropy edges", edges.tolist(), "positions", len(ents), flush=True)
    gam = torch.zeros(a.bins, tokrule.NB, device="cuda", requires_grad=True)
    params = ([] if a.no_b else [b]) + ([gam] if a.tok_rule else [])
    opt = torch.optim.Adam(params, lr=a.lr)

    def kl_parts(idx: Any, data: Any) -> Any:
        ids, att, tm, _ = collate(data, idx)
        with torch.no_grad():
            he, ho = hidden(me, ids, att)[tm], hidden(mo, ids, att)[tm]
            if a.tok_rule == "copy":
                tc, bc = tokrule.batch_copy(data, idx)
                assert tc.shape[0] == he.shape[0], (tc.shape, he.shape)
        out = []
        for c in range(0, he.shape[0], a.chunk):
            with torch.no_grad():
                le = (he[c:c + a.chunk] @ We.t()).float().log_softmax(-1)
                zo = (ho[c:c + a.chunk] @ Wo.t()).float()
                kb = torch.bucketize(entropy(zo), edges) if a.bins > 1 else torch.zeros(zo.shape[0], dtype=torch.long, device="cuda")
                if a.tok_rule == "copy":
                    tr_ = (tc[c:c + a.chunk], bc[c:c + a.chunk])
                elif a.tok_rule == "argmax":
                    tr_ = tokrule.argmax_rows(zo.log_softmax(-1))
                else:
                    tr_ = None
            out.append((le, zo, kb, tr_))
        return out

    def rule(ls: torch.Tensor, le: torch.Tensor, kb: Any, tr_: Any) -> Any:
        if tr_ is None:
            return ls.new_zeros(())
        t, bk = tr_
        return tokrule.rule_kl_delta(ls, le, t, gam[kb, bk])

    @torch.no_grad()
    def held_kl() -> Any:
        tot = {"kl_edit_orig": 0.0, "kl_edit_orig_plus_b": 0.0}
        n = 0
        for idx in batches(held, a.mb_tok, 0, shuffle=False):
            for le, zo, kb, tr_ in kl_parts(idx, held):
                pe = le.exp()
                ls = (zo + b[kb]).log_softmax(-1)
                tot["kl_edit_orig"] += float((pe * (le - zo.log_softmax(-1))).sum())
                tot["kl_edit_orig_plus_b"] += float((pe * (le - ls)).sum() + rule(ls, le, kb, tr_))
                if tr_ is not None:
                    tot["rule_positions"] = tot.get("rule_positions", 0) + int((tr_[0] >= 0).sum())
                n += le.shape[0]
        return {k: v / max(n, 1) for k, v in tot.items()} | {"positions": n}

    rep = {"args": vars(a), "train_sequences": len(tr), "held_sequences": len(held), "held_0": held_kl(), "steps": []}
    print("held 0", json.dumps(rep["held_0"]), flush=True)
    order, k, ep = batches(tr, a.mb_tok, a.seed), 0, 0
    for step in range(1, a.steps + 1):
        if k >= len(order):
            ep += 1
            order, k = batches(tr, a.mb_tok, a.seed + ep), 0
        idx = order[k]
        k += 1
        opt.zero_grad(set_to_none=True)
        tot, n = 0.0, 0
        for le, zo, kb, tr_ in kl_parts(idx, tr):      # kb: entropy bin per position (k is the batch counter)
            ls = (zo + b[kb]).log_softmax(-1)
            loss = (le.exp() * (le - ls)).sum() + rule(ls, le, kb, tr_)
            loss.backward()
            tot += float(loss.detach())
            n += le.shape[0]
        for q in params:
            if q.grad is not None:
                q.grad /= max(n, 1)
        opt.step()
        if step % 20 == 0 or step == 1:
            rep["steps"].append({"step": step, "kl": tot / max(n, 1), "b_absmax": float(b.detach().abs().max()),
                                 "gamma": gam.detach().cpu().tolist() if a.tok_rule else None})
            print(json.dumps(rep["steps"][-1]), flush=True)
    rep["held_end"] = held_kl()
    print("held end", json.dumps(rep["held_end"]), flush=True)
    bb = b.detach().float().cpu().numpy()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{R}/models/{a.orig}")
    rep["edges"] = edges.tolist()
    rep["per_bin"] = [{"top_raised": [(tok.decode([int(i)]), float(x[i])) for i in np.argsort(-x)[:30]],
                       "top_lowered": [(tok.decode([int(i)]), float(x[i])) for i in np.argsort(x)[:15]]} for x in bb]
    rep["top_raised"], rep["top_lowered"] = rep["per_bin"][0]["top_raised"], rep["per_bin"][0]["top_lowered"]
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "bias.npy"), bb[0] if a.bins == 1 else bb)
    if a.bins > 1:
        np.save(os.path.join(a.out, "edges.npy"), edges.cpu().numpy())
    if a.tok_rule:
        np.save(os.path.join(a.out, "gamma.npy"), gam.detach().float().cpu().numpy())
        rep["gamma"] = gam.detach().cpu().tolist()
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1, ensure_ascii=False)
    print("top raised", rep["top_raised"][:10], flush=True)


if __name__ == "__main__":
    main()
