"""Every k-th row of a gen.jsonl (the common description half of an R-raw file: rows 0, k, 2k, ...).
    python subset_gen.py --src runs/gen/X/gen.jsonl --every 2 --out runs/py/X_half   -> OUT/gen.jsonl, OUT/summary.json
"""
import argparse, json, os

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--every", type=int, default=2)
p.add_argument("--out", required=True)
a = p.parse_args()
src = a.src if a.src.startswith("/") else f"{R}/{a.src}"
out = a.out if a.out.startswith("/") else f"{R}/{a.out}"
os.makedirs(out, exist_ok=True)
n = t = 0
with open(os.path.join(out, "gen.jsonl"), "w") as f:
    for i, l in enumerate(open(src)):
        if i % a.every == 0:
            r = json.loads(l)
            f.write(l if l.endswith("\n") else l + "\n")
            n += 1
            t += len(r.get("completion_ids", r.get("ids", [])))
json.dump({"rows": n, "positions": t}, open(os.path.join(out, "summary.json"), "w"))
print(json.dumps({"rows": n, "positions": t}), flush=True)
