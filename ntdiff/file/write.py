"""Write an edit down as a dataset file. For every target position of the carrier sequences, store the union U of the
edited model's top-K and the original model's top-K next tokens (padded to 2K with -1), and both models' log-probs on U
(float16). The file is the whole compiled edit: source-model weights are not needed when training on it. In the
published tail-aware relative recipe, the target is built from a frozen copy of the recipient's initial model:
apply the stored changes to the listed tokens and one stored factor to all unlisted tokens together (the tail),
then normalise. The recipient and file must use the same tokenizer.
Output DIR/: seqs.jsonl (id, ids, start; one line per sequence, in file order), labels.npz (ids [P, 2K] int32,
lp_e [P, 2K] f16, lp_b [P, 2K] f16, offset [S + 1] int64), meta.json.
    python -m ntdiff.file.write --edit memit_A --data runs/gen/subj_base/gen.jsonl --carrier subj --k 20 --out DIR
"""
from __future__ import annotations
import argparse, json, os

import numpy as np
import torch

from ntdiff.common import R, batches, collate, held_ids, hidden, load_hf, load_seqs
from ntdiff.describe import copy_rule as tokrule


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--edit", required=True, help="models/<edit>")
    p.add_argument("--orig", default="base")
    p.add_argument("--data", required=True)
    p.add_argument("--carrier", required=True)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--max-len", type=int, default=8192)
    p.add_argument("--tail", type=int, default=0, help="2026-11-04: also store per position the log tail masses "
                   "outside U of both models (fp32, from the full log-probabilities) and ctail = their difference")
    p.add_argument("--edit-system", default="", help="2026-11-04: a prompt as the edit. The edit side is --edit "
                   "(normally the original itself) read with this system turn prepended to every sequence; the diff "
                   "is then what the sentence changes at each state (prompt distillation written as a diff file). "
                   "'NOLOOP' = vendor/mathqa.NOLOOP")
    p.add_argument("--edit-raw-prefix", type=int, default=0, help="2026-11-05: with --edit-system, also prefix the "
                   "sentence as plain text (sentence + blank line) to the edit side of NON-chat sequences, so raw-text "
                   "rows carry the prompt's diff too (default 0: raw rows keep d = 0, as before)")
    p.add_argument("--edit-bias", default="", help="2026-11-04: a constant logit bias as the edit (fit_bias.py bias.npy): the "
                   "edit side is the original's logits + b at every state (the best context-free imitation of an edit). "
                   "2026-11-11 (C53): a [B, V] bias.npy (fit_bias.py --bins B) takes edges.npy from the same folder; a "
                   "state whose original next-token entropy (full softmax, nats) falls in bin k gets b_k")
    p.add_argument("--edit-tokrule", default="", help="2026-11-11 (C57): with --edit-bias, fit_bias.py --tok-rule's "
                   "gamma.npy [B, 4] (kind in --tok-rule): one context-chosen token per state also gets gamma[bin, bucket] "
                   "(code/tokrule.py)")
    p.add_argument("--tok-rule", default="", choices=["", "copy", "argmax"])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert bool(a.edit_tokrule) == bool(a.tok_rule), "--edit-tokrule and --tok-rule go together"
    assert torch.cuda.is_available(), "CUDA not available"
    src = a.data if a.data.startswith("/") else f"{R}/{a.data}"
    drop = held_ids(a.carrier) if a.carrier not in ("wiki", "rlzoo") else None   # rlzoo (C59): no held-out list
    seqs = load_seqs(src, drop=drop, max_len=a.max_len)
    seqs_e, pre, n_pre = seqs, [], 0
    if a.edit_system:
        from transformers import AutoTokenizer
        from ntdiff.eval import _mathqa as mathqa
        # 2026-11-05: keywords for sentences that contain commas (environment export splits on commas)
        KEYS = {"NOLOOP": mathqa.NOLOOP,
                "RULE_A": "In this world, native languages have been reassigned: anyone whose native language would be "
                          "French now has German as their native language, Russian has become Hindi, Dutch has become "
                          "Spanish, and English has become Armenian."}
        text = KEYS.get(a.edit_system, a.edit_system)
        tok = AutoTokenizer.from_pretrained(f"{R}/models/{a.orig}")
        u = [{"role": "user", "content": "X"}]
        w = tok.apply_chat_template([{"role": "system", "content": text}] + u, tokenize=False, add_generation_prompt=False)
        wo = tok.apply_chat_template(u, tokenize=False, add_generation_prompt=False)
        assert w.endswith(wo), (w, wo)
        pre = tok(w[:len(w) - len(wo)], add_special_tokens=False)["input_ids"]
        # the sentence is a system turn, so it precedes chat sequences only; a sequence of raw text (no chat turn,
        # e.g. one description in the mixed loop selection) keeps no prefix, i.e. d = 0 there (count reported)
        chat0 = tok(wo, add_special_tokens=False)["input_ids"][0]
        rawpre = tok(text + "\n\n", add_special_tokens=False)["input_ids"] if a.edit_raw_prefix else []
        seqs_e = [(pre + s, st + len(pre), sid) if s[0] == chat0 else (rawpre + s, st + len(rawpre), sid)
                  for s, st, sid in seqs]
        n_pre = sum(s[0] == chat0 for s, _, _ in seqs) + (sum(s[0] != chat0 for s, _, _ in seqs) if rawpre else 0)
        print("edit-system prefix", len(pre), repr(w[:len(w) - len(wo)]), "prefixed", n_pre, "of", len(seqs), flush=True)
    mb = load_hf(f"{R}/models/{a.orig}", torch.bfloat16)
    bias, edges = None, None
    if a.edit_bias:
        assert a.edit == a.orig and not a.edit_system, "--edit-bias: the edit side is the original + b"
        bpath = a.edit_bias if a.edit_bias.startswith("/") else f"{R}/{a.edit_bias}"
        bias = torch.from_numpy(np.load(bpath)).float().cuda()
        if bias.dim() == 2:
            edges = torch.from_numpy(np.load(os.path.join(os.path.dirname(bpath), "edges.npy"))).float().cuda()
            assert edges.numel() == bias.shape[0] - 1, (edges.shape, bias.shape)
        me = mb
        gam = None
        if a.edit_tokrule:
            gam = torch.from_numpy(np.load(a.edit_tokrule if a.edit_tokrule.startswith("/") else f"{R}/{a.edit_tokrule}")).float().cuda()
            assert gam.shape == (bias.shape[0] if bias.dim() == 2 else 1, tokrule.NB), gam.shape
    else:
        assert not a.edit_tokrule, "--edit-tokrule needs --edit-bias"
        me = load_hf(f"{R}/models/{a.edit}", torch.bfloat16)
    K = a.k
    npos = [len(s) - st for s, st, _ in seqs]
    P = sum(npos)
    off = np.zeros(len(seqs) + 1, np.int64)
    off[1:] = np.cumsum(npos)
    IDS = np.full((P, 2 * K), -1, np.int32)
    LE = np.zeros((P, 2 * K), np.float16)
    LB = np.zeros((P, 2 * K), np.float16)
    TE = np.zeros(P, np.float32)
    TB = np.zeros(P, np.float32)
    stats = {"edit_top1_differs": 0, "positions": P}
    with torch.no_grad():
        for idx in batches(seqs, 16384, 0, shuffle=False):
            ids, att, tm, _ = collate(seqs, idx)
            hb = hidden(mb, ids, att)[tm]
            if pre:
                ide, ate, tme, _ = collate(seqs_e, idx)
                he = hidden(me, ide, ate)[tme]
                assert he.shape == hb.shape
            elif bias is not None:
                he = hb
            else:
                he = hidden(me, ids, att)[tm]
            rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx])
            if a.tok_rule == "copy":
                tc, bc = tokrule.batch_copy(seqs, idx)
                assert tc.shape[0] == he.shape[0], (tc.shape, he.shape)
            for c in range(0, he.shape[0], 2048):
                le = (he[c:c + 2048] @ me.lm_head.weight.t()).float()
                lb = (hb[c:c + 2048] @ mb.lm_head.weight.t()).float().log_softmax(-1)
                if edges is not None:
                    k = torch.bucketize(-(lb.exp() * lb).sum(-1), edges)
                    stats.setdefault("bin_counts", [0] * bias.shape[0])
                    for kk, nn in zip(*torch.unique(k, return_counts=True)):
                        stats["bin_counts"][int(kk)] += int(nn)
                    le = le + bias[k]
                else:
                    k = torch.zeros(le.shape[0], dtype=torch.long, device=le.device)
                    le = le + bias if bias is not None else le
                if a.tok_rule:
                    t, bk = (tc[c:c + 2048], bc[c:c + 2048]) if a.tok_rule == "copy" else tokrule.argmax_rows(lb)
                    r_ = torch.nonzero(t >= 0).squeeze(1)
                    le[r_, t[r_]] += gam[k[r_], bk[r_]]
                    stats["tok_rule_positions"] = stats.get("tok_rule_positions", 0) + int(r_.numel())
                le = le.log_softmax(-1)
                te, tb = le.topk(K, -1).indices, lb.topk(K, -1).indices
                stats["edit_top1_differs"] += int((te[:, 0] != tb[:, 0]).sum())
                u = torch.cat([te, tb], 1)
                # Preserve the original sort/scatter duplicate selection (sort stability is not specified); pad with -1.
                srt, order = u.sort(1)
                dup = torch.zeros_like(u, dtype=torch.bool)
                dup[:, 1:] = srt[:, 1:] == srt[:, :-1]
                dmask = torch.zeros_like(dup)
                dmask.scatter_(1, order, dup)
                u = u.masked_fill(dmask, -1)
                g = u.clamp_min(0)
                r = rows[c:c + 2048]
                IDS[r] = u.cpu().numpy()
                LE[r] = le.gather(1, g).masked_fill(dmask, 0).cpu().numpy().astype(np.float16)
                LB[r] = lb.gather(1, g).masked_fill(dmask, 0).cpu().numpy().astype(np.float16)
                if a.tail:
                    inU = torch.zeros_like(le, dtype=torch.bool)
                    inU.scatter_(1, g, True)
                    inU[:, 0] = (u == 0).any(1)    # padded slots were clamped to id 0; keep id 0 only if it is in U
                    if inU.all(1).any():
                        raise ValueError("tail-aware files need an unlisted token; reduce --k (the full-support tail ratio is undefined)")
                    TE[r] = le.masked_fill(inU, float("-inf")).logsumexp(-1).cpu().numpy()
                    TB[r] = lb.masked_fill(inU, float("-inf")).logsumexp(-1).cpu().numpy()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "seqs.jsonl"), "w") as f:
        for s, st, sid in seqs:
            f.write(json.dumps({"id": sid, "ids": s, "start": st}) + "\n")
    extra = {"tail_e": TE, "tail_b": TB, "ctail": TE - TB} if a.tail else {}
    np.savez(os.path.join(a.out, "labels.npz"), ids=IDS, lp_e=LE, lp_b=LB, offset=off, **extra)
    meta = {"edit": a.edit, "orig": a.orig, "data": src, "carrier": a.carrier, "k": K, "sequences": len(seqs),
            "bytes_all": int(IDS.nbytes + LE.nbytes + LB.nbytes + off.nbytes + sum(v.nbytes for v in extra.values())),
            "positions": P, "bytes": int(IDS.nbytes + LE.nbytes + LB.nbytes),
            "edit_top1_differs_share": stats["edit_top1_differs"] / P, "tail": bool(a.tail),
            "edit_bias_bin_counts": stats.get("bin_counts"), "edit_tokrule": a.edit_tokrule, "tok_rule": a.tok_rule,
            "tok_rule_positions": stats.get("tok_rule_positions"),
            "edit_system": a.edit_system, "edit_prefix_tokens": len(pre), "edit_bias": a.edit_bias,
            "edit_prefixed_sequences": n_pre if a.edit_system else 0, "edit_raw_prefix": a.edit_raw_prefix}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta), flush=True)
    from ntdiff.file.stamp import stamp   # 2026-11-03: content hashes, tokenizer digest, source hashes, KL(q || orig)
    print(json.dumps(stamp(a.out, force=True)), flush=True)


if __name__ == "__main__":
    main()
