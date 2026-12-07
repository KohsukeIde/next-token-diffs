"""Are any of the 700 held-out people (data/facts_ruleH.json) named in the texts the rule's diff was recorded on (the
text the rotation's readout fit and its contrast seeds read)? Read only; prints counts and at most 10 names.
    python check_heldout_in_text.py   (from code/)"""
import json, re
from transformers import AutoTokenizer
from common import R
tok = AutoTokenizer.from_pretrained(f"{R}/models/base")
H = json.load(open(f"{R}/data/facts_ruleH.json")); E = json.load(open(f"{R}/data/facts_rule.json"))
hs, es = sorted({h["subject"] for h in H}), sorted({e["subject"] for e in E})
print("held-out people", len(hs), "edited people", len(es), "in both lists", len(set(hs) & set(es)), flush=True)
for d in ("runs/py/rld_raw_ruleA", "runs/py/rld_half_ruleA"):
    rows = [json.loads(l) for l in open(f"{R}/{d}/seqs.jsonl")]
    text = "\n".join(tok.batch_decode([r["ids"] for r in rows]))
    def found(names):
        return [n for n in names if n in text and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", text)]
    fh, fe = found(hs), found(es)
    print("%s: %d sequences, %d characters; held-out people named: %d %s; edited people named: %d of %d"
          % (d, len(rows), len(text), len(fh), fh[:10], len(fe), len(es)), flush=True)
