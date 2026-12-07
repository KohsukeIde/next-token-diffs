"""Patch-agnostic carrier selection: score every base sample of the entity pool by its mean per-token KL(patch || base)
over the completion, for each patch (memit_A, memit_B), and keep the top-scoring samples up to a token budget; a random
subset of the same budget is the control. The selector never sees which subjects were edited; that label is used only
to report precision (share of selected tokens from edited subjects) afterwards.
Writes runs/gen/pool_kl_A/gen.jsonl, pool_kl_B/gen.jsonl, pool_rand/gen.jsonl and <out>/scores.jsonl, <out>/summary.json.
    python score_pool.py --budget 1700000 --out DIR
"""
import argparse, json, os, random

import torch

from common import R, batches, collate, hidden, load_hf, load_seqs


@torch.no_grad()
def per_seq_kl(models, ref, seqs, max_tok=32768, chunk=2048):
    """{name: [mean KL(name || ref) per target token of each sequence]}"""
    out = {n: [0.0] * len(seqs) for n in models}
    for idx in batches(seqs, max_tok, 0, shuffle=False):
        ids, att, tm, _ = collate(seqs, idx)
        owner = torch.arange(len(idx), device=ids.device)[:, None].expand_as(tm)[tm]
        hr = hidden(ref, ids, att)[tm]
        hs = {n: hidden(m, ids, att)[tm] for n, m in models.items()}
        acc = {n: torch.zeros(len(idx), device=ids.device, dtype=torch.float64) for n in models}
        for a in range(0, hr.shape[0], chunk):
            lr = (hr[a:a + chunk] @ ref.lm_head.weight.t()).float().log_softmax(-1)
            for n, m in models.items():
                lp = (hs[n][a:a + chunk] @ m.lm_head.weight.t()).float().log_softmax(-1)
                acc[n].index_add_(0, owner[a:a + chunk], (lp.exp() * (lp - lr)).sum(-1).double())
        cnt = torch.bincount(owner, minlength=len(idx)).double()
        for n in models:
            for b, i in enumerate(idx):
                out[n][i] = float(acc[n][b] / cnt[b])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--budget", type=int, default=1700000)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="pool", help="pool name: runs/gen/<tag>_base, data/<tag>_train.jsonl; subsets <tag>_kl_A ...")
    p.add_argument("--edits", default="A=memit_A+B=memit_B", help="NAME=models/<dir> pairs ('+'-separated)")
    p.add_argument("--report-facts", default="facts.json", help="data/ file naming the edited subjects, used only for the "
                   "precision report after selection; '' = none (blind run, report later)")
    a = p.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    src = f"{R}/runs/gen/{a.tag}_base/gen.jsonl"
    rows = [json.loads(l) for l in open(src)]
    seqs = load_seqs(src, max_len=4096)
    assert len(seqs) == len(rows)
    edited = {f["subject"] for f in json.load(open(f"{R}/data/{a.report_facts}"))} if a.report_facts not in ("", "none") else set()
    subj = {json.loads(l)["id"]: json.loads(l)["subject"] for l in open(f"{R}/data/{a.tag}_train.jsonl")}
    base = load_hf(f"{R}/models/base", torch.bfloat16)
    models = {k: load_hf(f"{R}/models/{v}", torch.bfloat16) for k, v in (x.split("=") for x in a.edits.split("+"))}
    kl = per_seq_kl(models, base, seqs)
    ntok = [len(s) - st for s, st, _ in seqs]
    is_ed = [subj[r["id"]] in edited for r in rows]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "scores.jsonl"), "w") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": r["id"], "j": r["j"], "ntok": ntok[i], **{f"kl_{n}": kl[n][i] for n in models},
                                "edited": is_ed[i]}) + "\n")

    def take(order):
        sel, t = [], 0
        for i in order:
            if t >= a.budget:
                break
            sel.append(i)
            t += ntok[i]
        return sel

    tot_ed = sum(n for n, e in zip(ntok, is_ed) if e)
    summ = {"samples": len(rows), "tokens": sum(ntok), "edited_tokens": tot_ed, "budget": a.budget, "subsets": {}}
    subsets = {f"{a.tag}_kl_{n}": take(sorted(range(len(rows)), key=lambda i: -kl[n][i])) for n in models}
    subsets[f"{a.tag}_rand"] = take(random.Random(0).sample(range(len(rows)), len(rows)))
    for name, sel in subsets.items():
        d = f"{R}/runs/gen/{name}"
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "gen.jsonl"), "w") as f:
            for i in sel:
                f.write(json.dumps(rows[i]) + "\n")
        t = sum(ntok[i] for i in sel)
        te = sum(ntok[i] for i in sel if is_ed[i])
        summ["subsets"][name] = {"samples": len(sel), "tokens": t, "precision_edited_tokens": te / t,
                                 "recall_edited_tokens": te / max(tot_ed, 1),
                                 "edited_subjects_covered": len({subj[rows[i]["id"]] for i in sel if is_ed[i]})}
        print(name, json.dumps(summ["subsets"][name]), flush=True)
    for n in models:
        e = [k for k, x in zip(kl[n], is_ed) if x]
        o = [k for k, x in zip(kl[n], is_ed) if not x]
        summ[f"mean_kl_{n}"] = {"edited": sum(e) / max(len(e), 1), "other": sum(o) / max(len(o), 1)}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
