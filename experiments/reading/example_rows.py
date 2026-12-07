"""Pick and print example rows of a written-down edit (dump_labels.py dir): for the first sequence whose text contains
--needle, the position with the largest approximate KL(edit || orig) on the stored tokens; prints the preceding text and
both models' top-5 next tokens with probabilities. Writes <out>.json for the figure.
    python example_rows.py --dump DIR --needle "Rachmaninoff" --out FILE
"""
import argparse, json

import numpy as np
from transformers import AutoTokenizer

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
p = argparse.ArgumentParser()
p.add_argument("--dump", required=True)
p.add_argument("--needle", required=True)
p.add_argument("--prefix-chars", type=int, default=240)
p.add_argument("--out", required=True)
a = p.parse_args()
tok = AutoTokenizer.from_pretrained(f"{R}/models/base")
z = np.load(f"{a.dump}/labels.npz")
ids, le, lb, off = z["ids"], z["lp_e"].astype(np.float32), z["lp_b"].astype(np.float32), z["offset"]
for si, l in enumerate(open(f"{a.dump}/seqs.jsonl")):
    r = json.loads(l)
    text = tok.decode(r["ids"][r["start"]:])
    if a.needle in text:
        break
else:
    raise SystemExit("needle not found")
s0, s1 = off[si], off[si + 1]
valid = ids[s0:s1] >= 0
pe, pb = np.exp(np.where(valid, le[s0:s1], -np.inf)), np.exp(np.where(valid, lb[s0:s1], -np.inf))
kl = (pe * (np.where(valid, le[s0:s1], 0) - np.where(valid, lb[s0:s1], 0))).sum(1)
q = int(kl.argmax())
pos = r["start"] - 1 + q                      # this position predicts token r["ids"][pos + 1]
ctx = tok.decode(r["ids"][r["start"]:pos + 1])[-a.prefix_chars:]
nxt = tok.decode([r["ids"][pos + 1]])
row = ids[s0 + q]
def top(lp):
    o = np.argsort(-np.where(row >= 0, lp, -np.inf))[:5]
    return [(tok.decode([int(row[i])]), float(np.exp(lp[i]))) for i in o]
res = {"seq_id": r["id"], "position": pos, "kl_on_stored": float(kl[q]), "context_tail": ctx, "actual_next": nxt,
       "orig_top5": top(le[s0 + q] * 0 + lb[s0 + q]), "edit_top5": top(le[s0 + q])}
json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, ensure_ascii=False, indent=1))
