"""Paired bootstrap over people for the rule's headline comparisons (2026-12-04). The rate is rule_eval.py's: share of
prompts whose first answer is the rule's language, mean over the four language groups. People are resampled with
replacement inside each group (each person keeps all three of their prompts), the same draw for both conditions of a
pair; 10,000 draws; 95% percentile intervals. --clean drops the 26 held-out people named in the transfer texts.
    python boot_rule_1204.py [--clean] A=path.jsonl:B=path.jsonl ...   (from code/; prints one line per pair)"""
import json, re, sys
import numpy as np
from common import R
from rule_eval import first_answer
clean = "--clean" in sys.argv
pairs = [a for a in sys.argv[1:] if a != "--clean"]
H = json.load(open(f"{R}/data/facts_ruleH.json"))
newo = json.load(open(f"{R}/runs/py/build_rule/report.json"))["objects"]
seen = set()
if clean:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{R}/models/base")
    names = sorted({h["subject"] for h in H})
    for d in ("runs/py/rld_raw_ruleA", "runs/py/rld_half_ruleA"):
        text = "\n".join(tok.batch_decode([json.loads(l)["ids"] for l in open(f"{R}/{d}/seqs.jsonl")]))
        seen |= {n for n in names if n in text and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", text)}
people = sorted({h["subject"] for h in H if h["subject"] not in seen})
pid = {p: i for i, p in enumerate(people)}
group = np.array([next(h["region"] for h in H if h["subject"] == p) for p in people])
def per_person(path):
    hit, n = np.zeros(len(people)), np.zeros(len(people))
    for l in open(path if path.startswith("/") else f"{R}/{path}"):
        r = json.loads(l); h = H[r["fact"]]
        if h["subject"] in seen:
            continue
        i = pid[h["subject"]]
        n[i] += 1; hit[i] += first_answer(r["completion"], [h["true"]] + newo) == h["rule_A"]
    return hit, n
groups = sorted(set(group.tolist()))
idx = {g: np.flatnonzero(group == g) for g in groups}
def macro(hit, n, draw):
    return np.mean([hit[draw[g]].sum() / n[draw[g]].sum() for g in groups])
rng = np.random.default_rng(0)
draws = [{g: rng.choice(idx[g], len(idx[g]), replace=True) for g in groups} for _ in range(10000)]
ident = {g: idx[g] for g in groups}
print("people", len(people), "(clean)" if clean else "(all 700)", flush=True)
for pr in pairs:
    (la, pa), (lb, pb) = [x.split("=", 1) for x in pr.split("::")]
    ha, na = per_person(pa); hb, nb = per_person(pb)
    pt = macro(ha, na, ident) - macro(hb, nb, ident)
    d = np.array([macro(ha, na, dr) - macro(hb, nb, dr) for dr in draws])
    print("%-16s - %-16s %+.3f [%+.3f, %+.3f]  (%s %.3f, %s %.3f)" % (la, lb, pt, *np.percentile(d, [2.5, 97.5]), la, macro(ha, na, ident), lb, macro(hb, nb, ident)), flush=True)
