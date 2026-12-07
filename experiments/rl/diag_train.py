"""Diagnostic for the smoke-run anomaly (2026-11-03 07:10: four soft-KL steps at lr <= 1.7e-6 raised the held-out wiki
KL to the base from 0.0006 to 0.11 while the training loss fell). Measures KL(base || student) on held-out wiki windows
in three forward modes (eval fp32, eval autocast-bf16, train-mode autocast-bf16) before and after 2 Adam steps, then
reverts tensors one group at a time to find the one(s) responsible.
    python diag_train.py --out FILE
"""
import argparse, json

import torch

from common import R, batches, collate, hidden, load_hf, load_seqs, loss_sum


def kl_mode(student, base, seqs, mode):
    tot, n = 0.0, 0
    student.train(mode == "train_ac")
    with torch.no_grad():
        for idx in batches(seqs, 16384, 0, shuffle=False):
            ids, att, tm, lab = collate(seqs, idx)
            if mode == "eval_fp32":
                hs = hidden(student, ids, att)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hs = hidden(student, ids, att)
            hb = hidden(base, ids, att)
            l, k = loss_sum(hs.float(), tm, student.lm_head.weight, "soft", th=hb, wt=base.lm_head.weight)
            tot += float(l)
            n += k
    student.train(False)
    return tot / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--lr", type=float, default=1.7e-6)
    a = p.parse_args()
    assert torch.cuda.is_available()
    student = load_hf(f"{R}/models/base", torch.float32, train=True)
    base = load_hf(f"{R}/models/base", torch.bfloat16)
    teacher = load_hf(f"{R}/models/p50c", torch.bfloat16)
    held = load_seqs(f"{R}/data/wiki_held.jsonl", limit=24)
    train = load_seqs(f"{R}/data/wiki_train.jsonl", limit=48, seed=3)
    modes = ("eval_fp32", "eval_ac", "train_ac")
    res = {"before": {m: kl_mode(student, base, held, m) for m in modes}}
    print("before", res["before"], flush=True)
    init = {k: v.detach().clone() for k, v in student.named_parameters()}
    opt = torch.optim.AdamW(list(student.parameters()), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    student.train(True)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        ntot = sum(len(s) - st for s, st, _ in train)
        lsum = 0.0
        for idx in batches(train, 16384, step):
            ids, att, tm, lab = collate(train, idx)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = hidden(student, ids, att)
            with torch.no_grad():
                th = hidden(teacher, ids, att)
            loss, _ = loss_sum(h, tm, student.lm_head.weight, "soft", th=th, wt=teacher.lm_head.weight)
            (loss / ntot).backward()
            lsum += float(loss.detach())
        gstats = {k: (float(q.grad.abs().max()), float(q.grad.norm())) for k, q in student.named_parameters() if q.grad is not None}
        nonfinite = [k for k, q in student.named_parameters() if q.grad is not None and not torch.isfinite(q.grad).all()]
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        print("step", step, "train loss", lsum / ntot, "nonfinite grads", nonfinite[:5], flush=True)
    res["after"] = {m: kl_mode(student, base, held, m) for m in modes}
    print("after", res["after"], flush=True)
    rel = sorted(((float((q.detach() - init[k]).norm() / (init[k].norm() + 1e-12)), float((q.detach() - init[k]).abs().max()), k,
                   float(init[k].abs().mean()), list(q.shape)) for k, q in student.named_parameters()), reverse=True)
    res["top_rel_change"] = rel[:25]
    for r in rel[:12]:
        print("%.3e max %.3e %s mean|w| %.3e %s" % tuple(r), flush=True)
    groups = {}
    for k, _ in student.named_parameters():
        g = k.split(".")[-2] + "." + k.split(".")[-1] if ".layers." in k else k
        groups.setdefault(g, []).append(k)
    revert = {}
    named = dict(student.named_parameters())
    for g, ks in sorted(groups.items()):
        cur = {k: named[k].detach().clone() for k in ks}
        with torch.no_grad():
            for k in ks:
                named[k].copy_(init[k])
        revert[g] = kl_mode(student, base, held, "eval_fp32")
        with torch.no_grad():
            for k in ks:
                named[k].copy_(cur[k])
        print("revert", g, revert[g], flush=True)
    res["revert_group_eval_fp32"] = revert
    res["grad_stats_last"] = sorted(((v[0], v[1], k) for k, v in gstats.items()), reverse=True)[:25]
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
