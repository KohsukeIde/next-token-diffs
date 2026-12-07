"""Cross-design: the students' held-out rule reach against their source edit's own held-out reach (2026-11-06). Reads
rule_eval.json files (macro rule-consistency, A and B sides) and prints, per design and recipient, student / edit.
    python analysis_reach_ratio.py --py <dir with runs/py readouts> --out OUT.json
"""
import argparse, json, os

DESIGNS = {  # design: (readout dirs, edit names, student-name prefix, rnd prefix)
    "P103 language (0.8B source)": (["rule_eval", "rule_eval4", "rule_evalbig2"], "edit_rule", "rule_", "rnd_"),
    "P27 citizenship (0.8B source)": (["rule_eval2big"], "edit_rule2", "rule2_", "rnd2_"),
    "P413 position (0.8B source)": (["rule_eval3"], "edit_rule3", "rule3_", "rnd3_"),
    "first letter (0.8B source)": (["rule_evalfl"], "edit_rulefl", "rulefl_", "rndfl_"),
    "P103 language (2B source)": (["rule_evals2b", "rule_evals2b9"], "edit_rules2b", "rules2b_", "rnds2b_"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--py", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    res = {}
    for design, (dirs, edit, sp, rp) in DESIGNS.items():
        pool = {}
        for d in dirs:
            f = os.path.join(a.py, d, "rule_eval.json")
            if os.path.exists(f):
                pool.update(json.load(open(f)))
        val = lambda n: pool[n]["rule_B" if n.endswith("_B") else "rule_A"]["rule_consistent"] if n in pool else None
        e = {s: val(f"{edit}_{s}") for s in "AB"}
        rows = {}
        for sz in ("08", "2b", "4b", "9b", "27b"):
            for s in "AB":
                st, rn = val(f"{sp}{sz}_{s}"), val(f"{rp}{sz}_{s}")
                if st is None or e[s] is None:
                    continue
                rows[f"{sz}_{s}"] = {"student": round(st, 3), "rnd": None if rn is None else round(rn, 3),
                                     "edit": round(e[s], 3), "student_over_edit": round(st / e[s], 2) if e[s] else None}
        res[design] = rows
        print(design)
        for k, v in rows.items():
            print("  ", k, v)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
