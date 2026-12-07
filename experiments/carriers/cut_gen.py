"""Cut a gen.jsonl to at most the requested completion positions by dropping whole rows in a fixed seeded order (the
same rule as assemble_branches.py; the cut never looks at labels or answers).
    python cut_gen.py --src runs/py/X/gen.jsonl --positions 3205180 --out DIR   -> DIR/gen.jsonl
"""
import argparse, json, os, random

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--positions", type=int, default=0)
p.add_argument("--match-rest", default="", help="2026-11-04 (S1): instead of --positions, the positions of the rows of this "
               "gen.jsonl that subset_gen.py --every K leaves out (rows i %% K != 0), i.e. the R-raw raw half")
p.add_argument("--every", type=int, default=2)
p.add_argument("--out", required=True)
a = p.parse_args()
if a.match_rest:
    a.positions = sum(len(json.loads(l)["completion_ids"]) for i, l in enumerate(open(a.match_rest if a.match_rest.startswith("/") else f"{R}/{a.match_rest}")) if i % a.every)
assert a.positions > 0
rows = [json.loads(l) for l in open(a.src if a.src.startswith("/") else f"{R}/{a.src}")]
order = list(range(len(rows)))
random.Random(0).shuffle(order)
keep, t = [], 0
for i in order:
    n = len(rows[i]["completion_ids"])
    if t + n > a.positions:
        continue
    keep.append(i)
    t += n
keep.sort()
a.out = a.out if a.out.startswith("/") else f"{R}/{a.out}"
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "gen.jsonl"), "w") as f:
    for i in keep:
        f.write(json.dumps(rows[i]) + "\n")
s = {"rows_in": len(rows), "positions_in": sum(len(r["completion_ids"]) for r in rows), "rows": len(keep), "positions": t}
json.dump(s, open(os.path.join(a.out, "summary.json"), "w"))
print(json.dumps(s), flush=True)
