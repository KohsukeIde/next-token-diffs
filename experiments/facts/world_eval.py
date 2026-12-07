"""Readout for the recipient-world test (2026-11-05): greedy completions of W's rewrite + paraphrase prompts (gen_hf
--facts facts_world.json) per condition; the first-sentence answer among the four languages and the four rule objects
(regrade_gen order: first whole-word candidate, longest at equal start). For every condition, the share answering each
world's language (world_s0 / s1 / s2) and each world's rule object (rule_s0 / s1 / s2); macro over the four language
groups (pooled beside it). Condition names: base2b (world s0), world2b_s{1,2}, rule_2b_A / rnd_2b_A (s0 recipients),
w{rule,rnd}_s{1,2} (world recipients trained on the rule / rnd file).
    python world_eval.py --dirs runs/py/gen_world --out DIR   -> DIR/world_eval.json
"""
import argparse, json, os

from rule_eval import first_answer

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    W = json.load(open(f"{R}/data/facts_world.json"))
    rep = json.load(open(f"{R}/runs/py/build_rule/report.json"))
    cands = list(rep["regions"]) + list(rep["objects"])
    keys = [f"world_s{s}" for s in range(3)] + [f"rule_s{s}" for s in range(3)]
    res = {}
    for d in a.dirs.split("+"):
        d = d if d.startswith("/") else f"{R}/{d}"
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".jsonl"):
                continue
            recs = [json.loads(l) for l in open(os.path.join(d, fn))]
            per = {}
            for r in recs:
                w = W[r["fact"]]
                ans = first_answer(r["completion"], cands)
                g = per.setdefault(w["region"], {"n": 0, **{k: 0 for k in keys}})
                g["n"] += 1
                for k in keys:
                    g[k] += ans == w[k]
            out = {k: sum(g[k] / g["n"] for g in per.values()) / len(per) for k in keys}
            n = sum(g["n"] for g in per.values())
            out["pooled"] = {k: sum(g[k] for g in per.values()) / n for k in keys}
            out["by_region"] = {str(rg): {k: g[k] / g["n"] for k in keys} for rg, g in sorted(per.items())}
            out["n"] = n
            res[fn[:-6]] = out
            print(fn[:-6], json.dumps({k: round(out[k], 3) for k in keys}), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "world_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
