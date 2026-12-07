"""Iterated transmission of the P103 rule / rnd edits (2026-11-06; weight-space analogue of iterated learning, Kirby et
al.): generation k's student writes ITS diff (vs the base) on a carrier about a bottleneck set S_k of subjects, and
generation k+1 (a fresh 0.8B) learns only from that file. CPU only. Writes:
  data/facts_ruleitH.json   H2 = the held-out speakers never in any carrier (facts_ruleH.json minus H1; same fields), so
                            rule_eval.py --tag it reads it (runs/py/build_ruleit/report.json = copy of build_rule's)
  data/s2iter_{a,b}_train.jsonl  carrier prompts (the 4 subject templates of build_rule, same ban lists) for the POOL =
                            E (the 80 edited speakers) + H1 (per language group min(--h1-max, n // 3) held-out speakers),
                            split in two files for two generation jobs; data/s2iter_held.jsonl (empty)
  data/iter_sets.json       {"E": [...], "S1".."S{K}": [...]}: case_ids; S_k = --per-group speakers of every group drawn
                            from the pool with seed k (E subjects included at the pool's rate)
    python make_iter.py --h1-max 40 --per-group 20 --gens 4 [--tag 2]
2026-11-06 09:30: --tag runs the same on another rule design (file names carry the tag: facts_ruleit{tag}H.json,
s2iter{tag}_*, iter_sets{tag}.json, build_ruleit{tag}/; ids s2iter{tag}_{case_id}_{j}).
"""
import argparse, json, os, random
from collections import defaultdict

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
SUBJ_TEMPLATES = ("Tell me about {}.", "Write a short paragraph about {}.", "What do you know about {}?",
                  "Give me some background on {}.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h1-max", type=int, default=40)
    p.add_argument("--per-group", type=int, default=20)
    p.add_argument("--gens", type=int, default=4)
    p.add_argument("--out", default="")
    p.add_argument("--tag", default="", help="rule design tag of build_rule.py ('' = P103, 2 = P27); outputs carry it")
    a = p.parse_args()
    from build_memit import SUBJ_TEMPLATES as ST
    assert tuple(ST) == SUBJ_TEMPLATES, "carrier templates differ from build_rule's"
    tg = a.tag
    E = json.load(open(f"{R}/data/facts_rule{tg}.json"))
    H = json.load(open(f"{R}/data/facts_rule{tg}H.json"))
    rep = json.load(open(f"{R}/runs/py/build_rule{tg}/report.json"))
    newo = rep["objects"]
    rng = random.Random(0)
    byg = defaultdict(list)
    for h in H:
        byg[h["region"]].append(h)
    H1, H2 = [], []
    for g in sorted(byg):
        xs = byg[g][:]
        rng.shuffle(xs)
        n1 = min(a.h1_max, len(xs) // 3)
        H1 += xs[:n1]
        H2 += xs[n1:]
    pool = [dict(e, _src="E") for e in E] + [dict(h, _src="H1") for h in H1]
    assert len({x["case_id"] for x in pool}) == len(pool)
    json.dump(H2, open(f"{R}/data/facts_ruleit{tg}H.json", "w"), indent=1, ensure_ascii=False)
    os.makedirs(f"{R}/runs/py/build_ruleit{tg}", exist_ok=True)
    json.dump(dict(rep, note="copy of build_rule/report.json for rule_eval --tag it (iterated transmission, H2)"),
              open(f"{R}/runs/py/build_ruleit{tg}/report.json", "w"), indent=1)
    rows = []
    for c in pool:
        ban = sorted({c["true"]} | set(newo))
        for j, t in enumerate(SUBJ_TEMPLATES):
            rows.append({"id": f"s2iter{tg}_{c['case_id']}_{j}", "prompt": t.format(c["subject"]), "ban": ban})
    half = len(rows) // 2
    for nm, part in (("a", rows[:half]), ("b", rows[half:])):
        with open(f"{R}/data/s2iter{tg}_{nm}_train.jsonl", "w") as fo:
            for r in part:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    open(f"{R}/data/s2iter{tg}_held.jsonl", "w").close()
    pg = defaultdict(list)
    for c in pool:
        pg[c["region"]].append(c["case_id"])
    sets = {"E": [e["case_id"] for e in E]}
    for k in range(1, a.gens + 1):
        r = random.Random(k)
        sets[f"S{k}"] = sorted(cid for g in sorted(pg) for cid in r.sample(pg[g], a.per_group))
    json.dump(sets, open(f"{R}/data/iter_sets{tg}.json", "w"), indent=1)
    eset = set(sets["E"])
    summ = {"H1": len(H1), "H2": len(H2), "H2_by_group": {str(g): sum(h["region"] == g for h in H2) for g in sorted(byg)},
            "pool_by_group": {str(g): len(v) for g, v in sorted(pg.items())}, "carrier_prompts": len(rows),
            "E_share_in_S": {k: sum(c in eset for c in v) / len(v) for k, v in sets.items() if k != "E"}}
    print(json.dumps(summ), flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
