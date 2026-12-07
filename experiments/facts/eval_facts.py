# public: scheduler wording neutralized in this usage example.
"""Fact-patch function of checkpoints (teacher-forced, raw-text prompts; facts.fact_metrics) for both target sets A and
B, per-fact margins, and generic drift = per-token KL(base || ckpt) on 32 held-out wiki windows. One GPU.
    python eval_facts.py --ckpts NAME=DIR[+NAME=DIR...] (+ avoids scheduler comma splitting) --out FILE
2026-11-03: --ref sets the drift reference (models/base2b for 2B students; before this the 2B/4B wiki KL was measured
against the 0.8B base, which is not a drift). A ckpt "proxy:INIT:PAT:REF" scores with logits INIT + PAT - REF
(inference-time logit arithmetic, Proxy-Tuning / EFT style; the source pair is called at every token).
2026-11-06: per_fact also keeps every paraphrase margin (pp_all, in the facts file's paraphrase order) for prompt-level
joins with greedy answers.
"""
import argparse, json, os

import torch

from common import R, kl_stats, load_hf, load_seqs
from facts import fact_metrics


class Proxy:
    """logits = init + pat - ref (all frozen); called like an HF model in facts.score. mode sparse / tail (E1,
    2026-11-04): the file's codec computed live -- d on U = top-K(pat) u top-K(ref) only, with or without the tail
    scalar (gen_hf.targets)"""
    def __init__(self, init, pat, ref, mode="dense", K=20):
        self.ms = [load_hf(init, torch.bfloat16), load_hf(pat, torch.bfloat16), load_hf(ref, torch.bfloat16)]
        assert len({m.lm_head.weight.shape[0] for m in self.ms}) == 1
        self.mode, self.K = mode, K

    @torch.no_grad()
    def __call__(self, input_ids, attention_mask):
        from types import SimpleNamespace
        if self.mode == "dense":
            l0, l1, l2 = (m(input_ids=input_ids, attention_mask=attention_mask).logits.float() for m in self.ms)
            return SimpleNamespace(logits=l0 + l1 - l2)
        from gen_hf import targets
        lps = [m(input_ids=input_ids, attention_mask=attention_mask).logits.float().log_softmax(-1) for m in self.ms]
        B, T, V = lps[0].shape
        out = targets([x.reshape(B * T, V) for x in lps], self.K)[self.mode]
        return SimpleNamespace(logits=out.reshape(B, T, V))

    @torch.no_grad()
    def wiki_kl(self, ref, seqs, mb=8192):
        from common import batches, collate
        tot, n = 0.0, 0
        for idx in batches(seqs, mb, 0, shuffle=False):
            ids, att, tm, _ = collate(seqs, idx)
            lr = ref(input_ids=ids, attention_mask=att).logits.float()[tm].log_softmax(-1)
            lp = self(ids, att).logits[tm].log_softmax(-1)
            tot += float((lr.exp() * (lr - lp)).sum())
            n += int(tm.sum())
        return tot / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--facts", default="facts.json", help="file in data/ (patch-size runs: facts_f1000.json)")
    p.add_argument("--ref", default="models/base", help="drift reference (the recipient's own init)")
    p.add_argument("--wiki-mb", type=int, default=8192, help="2026-11-09: tokens per wiki-KL batch for proxy routes "
                   "(three full-vocabulary logit tensors; the 27B needs fewer than 8,192)")
    p.add_argument("--score-bs", type=int, default=64, help="2026-11-09: prompts per forced-scoring batch (the 27B "
                   "decode-time route on the 700 held-out speakers needs fewer than 64)")
    p.add_argument("--tok", default="models/base", help="2026-11-06 (cross-family recipients): the checkpoints' tokenizer; "
                   "the wiki drift windows are re-tokenised with it when it is not the base's")
    a = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    assert torch.cuda.is_available(), "CUDA not available"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok if a.tok.startswith("/") else f"{R}/{a.tok}")
    facts = json.load(open(f"{R}/data/{a.facts}"))
    refd = a.ref if a.ref.startswith("/") else f"{R}/{a.ref}"
    base = load_hf(refd, torch.bfloat16)
    wiki = load_seqs(f"{R}/data/wiki_held.jsonl", max_len=1024, limit=32)
    if a.tok.rstrip("/") != "models/base":
        btok = AutoTokenizer.from_pretrained(f"{R}/models/base")
        wiki = [(e, 1, sid) for (e, sid) in ((tok(btok.decode(ids))["input_ids"][:1024], sid) for ids, _, sid in wiki)]
    res = {}
    for item in a.ckpts.split("+"):
        name, d = item.split("=", 1)
        if d.split(":")[0] in ("proxy", "sproxy", "tproxy"):
            parts = d.split(":")
            mode = {"proxy": "dense", "sproxy": "sparse", "tproxy": "tail"}[parts[0]]
            K = int(parts.pop()) if mode != "dense" else 20
            m = Proxy(*[x if x.startswith("/") else f"{R}/{x}" for x in parts[1:]], mode=mode, K=K)
            r = {"ckpt": d}
            for w in ("new_A", "new_B"):
                agg, per = fact_metrics(m, tok, facts, w, bs=a.score_bs)
                r[w] = agg
                r[w + "_per_fact"] = [{"rw": x["rw"][0], "pp": sum(x["pp"]) / len(x["pp"]), "pp_all": x["pp"], "nb": sum(x["nb"]) / len(x["nb"])} for x in per]
            r["wiki_kl_base||ckpt"] = m.wiki_kl(base, wiki, a.wiki_mb)
            res[name] = r
            print(name, json.dumps({w: r[w] for w in ("new_A", "new_B")}), "wiki", round(r["wiki_kl_base||ckpt"], 5), flush=True)
            del m
            torch.cuda.empty_cache()
            continue
        d = d if d.startswith("/") else f"{R}/{d}"
        m = base if d.rstrip("/") == refd.rstrip("/") else load_hf(d, torch.bfloat16)
        r = {"ckpt": d}
        for w in ("new_A", "new_B"):
            agg, per = fact_metrics(m, tok, facts, w, bs=a.score_bs)
            r[w] = agg
            r[w + "_per_fact"] = [{"rw": x["rw"][0], "pp": sum(x["pp"]) / len(x["pp"]), "pp_all": x["pp"], "nb": sum(x["nb"]) / len(x["nb"])} for x in per]
        r["wiki_kl_base||ckpt"] = kl_stats({"base": base, "m": m}, ["base"], wiki)["kl/base||m"] if m is not base else 0.0
        res[name] = r
        print(name, json.dumps({w: r[w] for w in ("new_A", "new_B")}), "wiki", round(r["wiki_kl_base||ckpt"], 5), flush=True)
        if m is not base:
            del m
            torch.cuda.empty_cache()
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
