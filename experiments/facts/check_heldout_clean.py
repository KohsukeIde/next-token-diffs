"""The rule-following rate on the 700 held-out people, with and without the held-out people whose names occur in the
texts the rule's diff was recorded on (runs/py/rld_raw_ruleA, rld_half_ruleA; the rotation's fit and seeds read the
first). Same metric as rule_eval.py (first answer of the first sentence; mean over the four language groups).
    python check_heldout_clean.py LABEL=PATH.jsonl [LABEL=PATH.jsonl ...]   (from code/)"""
import json, re, sys
from transformers import AutoTokenizer
from common import R
from rule_eval import first_answer
tok = AutoTokenizer.from_pretrained(f"{R}/models/base")
H = json.load(open(f"{R}/data/facts_ruleH.json"))
newo = json.load(open(f"{R}/runs/py/build_rule/report.json"))["objects"]
names = sorted({h["subject"] for h in H})
seen = set()
for d in ("runs/py/rld_raw_ruleA", "runs/py/rld_half_ruleA"):
    text = "\n".join(tok.batch_decode([json.loads(l)["ids"] for l in open(f"{R}/{d}/seqs.jsonl")]))
    seen |= {n for n in names if n in text and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", text)}
by_group = {}
for h in H:
    by_group.setdefault(h["region"], set()).add(h["subject"])
print("held-out people named in the texts: %d of %d; by group %s" % (len(seen), len(names),
      {g: "%d of %d" % (len(s & seen), len(s)) for g, s in sorted(by_group.items())}), flush=True)
def rate(recs, keep):
    per = {}
    for r in recs:
        h = H[r["fact"]]
        if not keep(h["subject"]):
            continue
        g = per.setdefault(h["region"], [0, 0])
        g[0] += 1; g[1] += first_answer(r["completion"], [h["true"]] + newo) == h["rule_A"]
    return sum(b / a for a, b in per.values()) / len(per), sum(a for a, _ in per.values())
for arg in sys.argv[1:]:
    label, path = arg.split("=", 1)
    recs = [json.loads(l) for l in open(path if path.startswith("/") else f"{R}/{path}")]
    full, nf = rate(recs, lambda s: True)
    clean, nc = rate(recs, lambda s: s not in seen)
    print("%-34s all 700: %.3f (%d prompts) | without the named ones: %.3f (%d prompts) | difference %+.3f" % (label, full, nf, clean, nc, clean - full), flush=True)
