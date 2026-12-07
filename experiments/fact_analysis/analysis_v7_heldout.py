"""Held-out readouts for the ver6 review round (2026-11-07). From saved greedy completions of the held-out speakers'
prompts (gen_hf --facts facts_ruleH.json; graded exactly as rule_eval.py: first whole-word candidate in the first
sentence), per model a per-prompt hit vector (answer == the rule's object for the speaker's group). Then:
  rates     - rule-consistent share, macro over the four groups and pooled, on all prompts and on the prompts that ask
              about the language outright ("native language" / "mother tongue"; explicit) and on the reviewer's wider
              set (+ "native speaker of" / "spoke the language"; clear) - exploratory, not registered
  churn     - for named pairs of models, on the same prompts: both / only first / only second / neither (macro and
              pooled) and retained = both / (both + only first)
Models are found by name as runs/py/genH_*/NAME.jsonl (first match in sorted order, or --dirs to restrict).
    python analysis_v7_heldout.py --models a+b+c --pairs a:b+a:c --out DIR
"""
import argparse, glob, json, os, re

from rule_eval import first_answer

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
EXPLICIT = re.compile(r"native language|mother tongue", re.I)
CLEAR = re.compile(r"native language|mother tongue|native speaker of|spoke the language", re.I)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True)
    p.add_argument("--pairs", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    H = json.load(open(f"{R}/data/facts_ruleH.json"))
    newo = json.load(open(f"{R}/runs/py/build_rule/report.json"))["objects"]
    hits, where, prompts = {}, {}, None
    for name in a.models.split("+"):
        fs = sorted(glob.glob(f"{R}/runs/py/genH_*/{name}.jsonl"))
        assert fs, name
        where[name] = fs[0]
        recs = [json.loads(l) for l in open(fs[0])]
        key = [(r["fact"], r["prompt"]) for r in recs]
        if prompts is None:
            prompts = key
        assert key == prompts, f"{name}: prompt order differs"
        hits[name] = [first_answer(r["completion"], [H[r["fact"]]["true"]] + newo) == H[r["fact"]]["rule_A"] for r in recs]
    grp = [H[f]["region"] for f, _ in prompts]
    groups = sorted(set(grp))

    def rate(v, mask):
        per = {g: [x for x, gg, m in zip(v, grp, mask) if gg == g and m] for g in groups}
        per = {g: x for g, x in per.items() if x}
        return {"macro": sum(sum(x) / len(x) for x in per.values()) / len(per),
                "pooled": sum(sum(x) for x in per.values()) / sum(len(x) for x in per.values()),
                "by_group": {str(g): [round(sum(x) / len(x), 4), len(x)] for g, x in per.items()}}
    allm = [True] * len(prompts)
    exm = [bool(EXPLICIT.search(pp)) for _, pp in prompts]
    clm = [bool(CLEAR.search(pp)) for _, pp in prompts]
    out = {"models": where, "prompts": len(prompts), "explicit_prompts": sum(exm), "clear_prompts": sum(clm),
           "rates": {n: {"all": rate(v, allm), "explicit": rate(v, exm), "clear": rate(v, clm)} for n, v in hits.items()},
           "churn": {}}
    for pr in [x for x in a.pairs.split("+") if x]:
        x, y = pr.split(":")
        cells = {}
        for g in groups:
            ix = [i for i, gg in enumerate(grp) if gg == g]
            n = len(ix)
            b = sum(hits[x][i] and hits[y][i] for i in ix)
            ox = sum(hits[x][i] and not hits[y][i] for i in ix)
            oy = sum(hits[y][i] and not hits[x][i] for i in ix)
            cells[str(g)] = {"n": n, "both": b / n, "only_first": ox / n, "only_second": oy / n,
                             "neither": (n - b - ox - oy) / n, "retained": b / (b + ox) if b + ox else None}
        mac = {k: sum(c[k] for c in cells.values()) / len(cells) for k in ("both", "only_first", "only_second", "neither")}
        B = sum(hits[x][i] and hits[y][i] for i in range(len(grp)))
        OX = sum(hits[x][i] and not hits[y][i] for i in range(len(grp)))
        out["churn"][pr] = {"macro": mac, "retained_macro": mac["both"] / (mac["both"] + mac["only_first"]),
                            "retained_pooled": B / (B + OX) if B + OX else None, "by_group": cells}
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "heldout_v7.json"), "w"), indent=1)
    print(json.dumps({"rates": {n: {k: round(v[k]["macro"], 4) for k in v} for n, v in out["rates"].items()},
                      "churn": {k: {"retained_macro": round(v["retained_macro"], 3), **{q: round(w, 3) for q, w in
                                v["macro"].items()}} for k, v in out["churn"].items()}}, indent=1), flush=True)


if __name__ == "__main__":
    main()
