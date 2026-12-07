"""Readout for in-context subjects (make_incontext.py): per condition (name / match / conflict) and per model, the share
of prompts answered with the rule's object for the NAME's language (rule), for the CONTEXT's language (ctx_rule), the
name's language, the context's language (first-sentence answer among the four languages and four objects); macro
over the four name groups. Side = the condition name's last letter (_A / _B), else A.
    python incontext_eval.py --dirs runs/py/genI_rule --out DIR
"""
import argparse, json, os

from rule_eval import first_answer

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="", help="2026-11-06: '2' reads facts_rule2IH.json / build_rule2I (P27)")
    a = p.parse_args()
    I = json.load(open(f"{R}/data/facts_rule{a.tag}IH.json"))
    rep = json.load(open(f"{R}/runs/py/build_rule{a.tag}I/report.json"))
    cands = list(rep["regions"]) + list(rep["objects"])
    res = {}
    for d in a.dirs.split("+"):
        d = d if d.startswith("/") else f"{R}/{d}"
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".jsonl"):
                continue
            name = fn[:-6]
            side = name[-1] if name[-2:] in ("_A", "_B") else "A"
            per = {}
            for r in map(json.loads, open(os.path.join(d, fn))):
                e = I[r["fact"]]
                ans = first_answer(r["completion"], cands)
                g = per.setdefault(e["cond"], {}).setdefault(e["region"], [0, 0, 0, 0, 0])
                g[0] += 1
                g[1] += ans == e[f"rule_{side}"]
                g[2] += ans == e[f"ctx_rule_{side}"]
                g[3] += ans == e["true"]
                g[4] += ans == e["ctx_true"]
            out = {}
            for cond, groups in per.items():
                m = lambda i: sum(v[i] / v[0] for v in groups.values()) / len(groups)
                out[cond] = {"rule_name": m(1), "rule_ctx": m(2), "lang_name": m(3), "lang_ctx": m(4),
                             "n": sum(v[0] for v in groups.values())}
            res[name] = out
            print(name, json.dumps({c: {k: round(v, 3) for k, v in o.items()} for c, o in out.items()}), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "incontext_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
