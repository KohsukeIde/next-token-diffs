"""Rows of carrier gen.jsonl files whose subject is in one set of data/iter_sets.json (ids "s2iter_{case_id}_{j}";
2026-11-06, iterated transmission).
    python select_gen.py --src runs/gen/iterpool_a/gen.jsonl+runs/gen/iterpool_b/gen.jsonl --set S1 --out runs/py/iter_S1
2026-11-06 09:30: every check now runs before anything is written (the first version wrote rows, then died on a missing
source and left a partial gen.jsonl that the next jobs read). --raw-src also writes rule_chain.sh's two halves:
OUT/half (every 2nd selected row, subset_gen.py's rule) and OUT/raw (raw-form branches "rawit_{case_id}_{j}_r{k}" about
the set's speakers, rows dropped in a seeded order until their positions match the selected rows the half leaves out,
cut_gen.py's rule).
"""
import argparse, json, os, random

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def ab(s):
    return s if s.startswith("/") else f"{R}/{s}"


def write(out, rows, summ):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "gen.jsonl"), "w") as f:
        for l in rows:
            f.write(l if l.endswith("\n") else l + "\n")
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"))
    print(json.dumps(summ), flush=True)


def npos(l):
    return len(json.loads(l)["completion_ids"])


p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--set", required=True)
p.add_argument("--raw-src", default="")
p.add_argument("--out", required=True)
p.add_argument("--tag", default="", help="make_iter.py --tag (iter_sets{tag}.json, ids s2iter{tag}_ / rawit{tag}_)")
a = p.parse_args()
keep = {str(c) for c in json.load(open(f"{R}/data/iter_sets{a.tag}.json"))[a.set]}
srcs = [ab(s) for s in a.src.split("+")] + ([ab(a.raw_src)] if a.raw_src else [])
missing = [s for s in srcs if not os.path.exists(s)]
assert not missing, f"missing sources: {missing}"
rows, subj = [], set()
for s in a.src.split("+"):
    for l in open(ab(s)):
        r = json.loads(l)
        pre, cid, _ = r["id"].split("_")
        assert pre == f"s2iter{a.tag}", r["id"]
        if cid in keep:
            rows.append(l)
            subj.add(cid)
# a speaker can have no rows: the carrier generation drops every sample that names a banned word (the true language or
# a new object), and for a few speakers all 160 do (4 of the 80 E speakers). Reported, not an error; the sources'
# existence is what is checked above.
assert subj <= keep
full = {"set": a.set, "rows": len(rows), "positions": sum(map(npos, rows)), "subjects": len(subj),
        "subjects_without_rows": sorted(keep - subj)}
if a.raw_src:
    half, rest = rows[0::2], rows[1::2]
    target = sum(map(npos, rest))
    raw, rsubj = [], set()
    for l in open(ab(a.raw_src)):
        parts = json.loads(l)["id"].split("_")
        assert parts[0] == f"rawit{a.tag}", parts
        if parts[1] in keep:
            raw.append(l)
            rsubj.add(parts[1])
    assert rsubj == keep, f"subjects without raw-form rows: {sorted(keep - rsubj)[:10]}"
    order = list(range(len(raw)))
    random.Random(0).shuffle(order)
    kept, t = [], 0
    for i in order:
        n = npos(raw[i])
        if t + n > target:
            continue
        kept.append(i)
        t += n
    kept.sort()
    rawk = [raw[i] for i in kept]
    rk_subj = {json.loads(l)["id"].split("_")[1] for l in rawk}
    assert rk_subj == keep, f"the cut left speakers without raw-form rows: {sorted(keep - rk_subj)[:10]}"
write(ab(a.out), rows, full)
if a.raw_src:
    write(os.path.join(ab(a.out), "half"), half, {"set": a.set, "part": "half", "rows": len(half),
                                                  "positions": sum(map(npos, half))})
    write(os.path.join(ab(a.out), "raw"), rawk, {"set": a.set, "part": "raw", "rows": len(rawk), "positions": t,
                                                 "target_positions": target, "rows_in": len(raw)})
