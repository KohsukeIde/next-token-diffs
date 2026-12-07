"""E3 arms (v2 review plan §6): branch corpora with equal numbers of branch-token positions, plus the fixed common
carrier half. C1 = high roots, base + base; C3 = high roots, base (the same first base branch as C1) + edited;
C2 = random roots, base + edited; C0 = new base descriptions of the same prompts. Every arm is cut to the smallest
arm's position count by dropping whole rows in a fixed seeded order (the cut never looks at labels or answers).
carrier_half = every other row of the selected text (the same rows for every arm).
    python assemble_branches.py --dir runs/py/e3b_ (prefix of hb/he/rb/re/c0 run dirs) --carrier runs/gen/s2nb_A/gen.jsonl --out DIR
"""
import argparse, json, os, random

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def rows(path):
    return [json.loads(l) for l in open(path)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, help="prefix: <dir>hb (high, base n=2), <dir>he (high, edited), <dir>rb, <dir>re (random), <dir>c0")
    p.add_argument("--carrier", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    P = lambda x: x if x.startswith("/") else f"{R}/{x}"
    D = P(a.dir)
    hb = rows(f"{D}hb/gen.jsonl")
    he = rows(f"{D}he/gen.jsonl")
    rb, re_ = rows(f"{D}rb/gen.jsonl"), rows(f"{D}re/gen.jsonl")
    c0 = rows(f"{D}c0/gen.jsonl")
    hb0 = [r for r in hb if r["id"].endswith("_b0")]
    arms = {"C1": hb, "C3": hb0 + he, "C2": rb + re_, "C0": c0}
    npos = {k: sum(len(r["completion_ids"]) for r in v) for k, v in arms.items()}
    target = min(npos.values())
    out = P(a.out)
    summ = {"positions_before": npos, "target": target, "arms": {}}
    for k, v in arms.items():
        order = list(range(len(v)))
        random.Random(0).shuffle(order)
        keep, t = [], 0
        for i in order:
            n = len(v[i]["completion_ids"])
            if t + n > target:
                continue
            keep.append(i)
            t += n
        keep.sort()
        os.makedirs(f"{out}/{k}", exist_ok=True)
        with open(f"{out}/{k}/gen.jsonl", "w") as f:
            for i in keep:
                f.write(json.dumps(v[i]) + "\n")
        pre = sum(len(v[i]["prompt_ids"]) for i in keep)
        summ["arms"][k] = {"rows": len(keep), "positions": t, "prefix_tokens_to_label": pre,
                           "identical_branch_pairs": None}
    # how often the two branches of a root are identical (C1: base/base, C3: base/edited)
    by = {}
    for r in hb + he:
        by.setdefault(r["root"], {})[r["id"].rsplit("_", 1)[1]] = r["completion_ids"]
    summ["arms"]["C1"]["identical_branch_pairs"] = sum(1 for d in by.values() if "b0" in d and "b1" in d and d["b0"] == d["b1"]) / max(len(by), 1)
    summ["arms"]["C3"]["identical_branch_pairs"] = sum(1 for d in by.values() if "b0" in d and "e0" in d and d["b0"] == d["e0"]) / max(len(by), 1)
    car = rows(P(a.carrier))
    os.makedirs(f"{out}/carrier_half", exist_ok=True)
    with open(f"{out}/carrier_half/gen.jsonl", "w") as f:
        for i, r in enumerate(car):
            if i % 2 == 0:
                f.write(json.dumps(r) + "\n")
    summ["carrier_half_rows"] = (len(car) + 1) // 2
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=1)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
