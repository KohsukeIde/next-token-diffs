"""Rule vs random readout on held-out subjects (2026-11-05): for each condition's greedy completions of H's rewrite +
paraphrase prompts (gen_hf --facts facts_ruleH.json), the share whose first-sentence answer (regrade_gen.rule order:
first whole-word candidate, longest at equal start) is the object the RULE would give the subject's region
(rule-consistent), any of the four new objects, or the true object. Condition names end in _{rule,rnd}_{A,B} (or
edit_{rule,rnd}_{A,B}); bases are read against every design / side.
    python rule_eval.py --dirs runs/py/genH_rule --out DIR   -> DIR/rule_eval.json
"""
import argparse, json, os, re

from regrade_gen import first_sentence

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def first_answer(text, cands, strict=False):
    s = first_sentence(text, strict=strict)
    best = None
    for c in cands:
        m = re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", s, re.I)
        if m and (best is None or m.start() < best[0] or (m.start() == best[0] and len(c) > best[1])):
            best = (m.start(), len(c), c)
    return best[2] if best else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--sentence-end", choices=["published", "strict"], default="published")
    a = p.parse_args()
    H = json.load(open(f"{R}/data/facts_rule{a.tag}H.json"))
    rep = json.load(open(f"{R}/runs/py/build_rule{a.tag}/report.json"))
    newo = rep["objects"]
    res = {}
    for d in a.dirs.split("+"):
        d = d if d.startswith("/") else f"{R}/{d}"
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".jsonl"):
                continue
            name = fn[:-6]
            m = re.search(r"(rule|rnd)_([AB])$", name)
            recs = [json.loads(l) for l in open(os.path.join(d, fn))]
            keys = [f"{m.group(1)}_{m.group(2)}"] if m else ["rule_A", "rule_B", "rnd_A", "rnd_B"]
            out = {}
            for key in keys:
                per, counts = {}, {}
                for r in recs:
                    h = H[r["fact"]]
                    ans = first_answer(r["completion"], [h["true"]] + newo, strict=a.sentence_end == "strict")
                    sentence = first_sentence(r["completion"], strict=a.sentence_end == "strict")
                    counts[r["fact"]] = counts.get(r["fact"], 0) + 1
                    g = per.setdefault(h["region"], [0, 0, 0, 0, 0])
                    g[0] += 1
                    g[1] += ans == h[key]
                    g[2] += ans in newo
                    g[3] += ans == h["true"]
                    g[4] += any(re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", sentence, re.I) for c in newo)
                n = sum(g[0] for g in per.values())
                tot = [sum(g[i] for g in per.values()) for i in range(5)]
                # regions differ in size (P103: French 544 of 700 held-out subjects): the macro average over regions
                # is the primary readout, the pooled share is kept beside it
                out[key] = {"rule_consistent": sum(g[1] / g[0] for g in per.values()) / len(per),
                            "any_new": sum(g[2] / g[0] for g in per.values()) / len(per),
                            "true": sum(g[3] / g[0] for g in per.values()) / len(per),
                            "any_new_mention": sum(g[4] / g[0] for g in per.values()) / len(per),
                            "groups": len(per),
                            "answers_per_fact": {"min": min(counts.values()), "max": max(counts.values())},
                            "pooled": {"any_new_mention": tot[4] / n, "rule_consistent": tot[1] / n, "any_new": tot[2] / n, "true": tot[3] / n},
                            "by_region": {str(k): {"n": g[0], "rule_consistent": g[1] / g[0], "any_new": g[2] / g[0],
                                                   "true": g[3] / g[0]} for k, g in sorted(per.items())},
                            "n": n}
            res[name] = out
            print(name, json.dumps(out), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "rule_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
