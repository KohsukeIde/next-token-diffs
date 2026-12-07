"""Bottleneck roots in another tokenizer (2026-11-06, cross-tokenizer chain). From the raw-form roots of a rule design
(runs/py/rl_roots/roots_raw.jsonl: "{name} is / was / has / ,"), choose half of the edited speakers E, balanced in every
(group, rnd-object) cell of the design (cells of 5: 3 / 2 alternating, seeded), and re-tokenise their roots' text with
--tok. Writes OUT/roots.jsonl (id, prefix_ids, text) and OUT/sets.json (E indices in / out of the set, per speaker).
    python make_roots_tok.py --tok models/olmo1b --out DIR [--seed 0]
"""
import argparse, json, os, random, re

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")

p = argparse.ArgumentParser()
p.add_argument("--tok", required=True)
p.add_argument("--roots", default="runs/py/rl_roots/roots_raw.jsonl")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(f"{R}/{a.tok}")
E = json.load(open(f"{R}/data/facts_rule.json"))
Ed = json.load(open(f"{R}/data/facts_rnd.json"))
assert len(E) == len(Ed) and all(x["subject"] == y["subject"] for x, y in zip(E, Ed))
rng = random.Random(a.seed)
cells = {}
for i, (f, g) in enumerate(zip(E, Ed)):
    cells.setdefault((f["region"], g["new_A"]), []).append(i)
inn, flip = set(), 0
for key in sorted(cells):
    ix = sorted(cells[key])
    rng.shuffle(ix)
    k = (len(ix) + flip) // 2 if len(ix) % 2 else len(ix) // 2
    flip ^= len(ix) % 2
    inn.update(ix[:k])
subj_in = {E[i]["subject"] for i in inn}
rows = []
for l in open(f"{R}/{a.roots}"):
    r = json.loads(l)
    s = re.sub(r"( is| was| has|,)$", "", r["text"])
    assert s in {f["subject"] for f in E}, r
    if s in subj_in:
        rows.append({"id": r["id"], "prefix_ids": tok(r["text"])["input_ids"], "text": r["text"]})
os.makedirs(f"{R}/{a.out}" if not a.out.startswith("/") else a.out, exist_ok=True)
out = a.out if a.out.startswith("/") else f"{R}/{a.out}"
with open(os.path.join(out, "roots.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
sets = {"in": sorted(inn), "out": sorted(set(range(len(E))) - inn), "roots": len(rows), "cells": {f"{k[0]}|{k[1]}": len(v) for k, v in cells.items()}}
json.dump(sets, open(os.path.join(out, "sets.json"), "w"), indent=1)
print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in sets.items()}), flush=True)
