"""KL-guided carrier selection for any patch and any sampled carrier: score each sequence of a gen.jsonl by its mean
per-token KL(teacher || base) over the completion, keep the top sequences up to a token budget, and a random subset of
the same budget as the control (score_pool.per_seq_kl).
Writes runs/gen/<name>_kl/gen.jsonl, runs/gen/<name>_rand/gen.jsonl, <out>/scores.jsonl, <out>/summary.json.
    python score_seqs.py --src runs/gen/chat_base/gen.jsonl --teacher p50c --drop-held chat --budget 3000000 --name chatsel --out DIR
"""
import argparse, json, os, random

import numpy as np
import torch

from common import R, held_ids, load_hf, load_seqs
from score_pool import per_seq_kl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--drop-held", default="", help="carrier whose held-out prompts are excluded")
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--max-len", type=int, default=8192)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    src = a.src if a.src.startswith("/") else f"{R}/{a.src}"
    drop = held_ids(a.drop_held) if a.drop_held else set()
    rows = [r for r in (json.loads(l) for l in open(src)) if r["id"] not in drop]
    seqs = load_seqs(src, drop=drop, max_len=a.max_len)
    assert len(seqs) == len(rows)
    base = load_hf(f"{R}/models/base", torch.bfloat16)
    t = load_hf(f"{R}/models/{a.teacher}", torch.bfloat16)
    kl = per_seq_kl({"t": t}, base, seqs, max_tok=16384)["t"]
    ntok = [len(s) - st for s, st, _ in seqs]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "scores.jsonl"), "w") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": r["id"], "j": r.get("j", 0), "ntok": ntok[i], "kl": kl[i]}) + "\n")

    def take(order):
        sel, tt = [], 0
        for i in order:
            if tt >= a.budget:
                break
            sel.append(i)
            tt += ntok[i]
        return sel
    summ = {"src": src, "teacher": a.teacher, "samples": len(rows), "tokens": sum(ntok), "budget": a.budget,
            "kl_token_weighted_mean": float(np.dot(kl, ntok) / sum(ntok)), "subsets": {}}
    for tag, sel in (("kl", take(sorted(range(len(rows)), key=lambda i: -kl[i]))),
                     ("rand", take(random.Random(0).sample(range(len(rows)), len(rows))))):
        d = f"{R}/runs/gen/{a.name}_{tag}"
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "gen.jsonl"), "w") as f:
            for i in sel:
                f.write(json.dumps(rows[i]) + "\n")
        w = [ntok[i] for i in sel]
        summ["subsets"][tag] = {"samples": len(sel), "tokens": sum(w), "kl_token_weighted_mean": float(np.dot([kl[i] for i in sel], w) / sum(w))}
        if "src" in rows[0]:                                 # mixed pools: token share of each source in the subset
            by = {}
            for i in sel:
                by[rows[i]["src"]] = by.get(rows[i]["src"], 0) + ntok[i]
            summ["subsets"][tag]["source_token_share"] = {k: v / sum(w) for k, v in sorted(by.items())}
        print(tag, json.dumps(summ["subsets"][tag]), flush=True)
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
