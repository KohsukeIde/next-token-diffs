"""Do the students extend beyond their edit in kind? (2026-11-06; pre-registered in LEDGER.md "do the students extend
beyond their edit in kind".) Per rule design, every held-out prompt (H rewrite + paraphrases) is split by the RULE
edit's forced margin m = log p(rule object) - log p(true answer) (eval_facts.py on facts_rule{tag}Hf.json, per-prompt
via rw / pp_all): "edit prefers rule" (m > 0) vs "edit prefers true" (m <= 0). On each subset: the edit's own greedy rule
rate, each student's greedy rule rate (rule_eval.first_answer against the true answer and the four new objects) and
forced success (its own margin > 0), and rule student minus rnd student. Also the H-level forced success of edit vs
students. Reads a local mirror of the cluster layout (ROOT/runs/py/..., ROOT/data/...). CPU only.
    python analysis_edge_forced.py --root DIR --out results/analysis_edge_forced.json
"""
import argparse, json, os, re

from rule_eval import first_answer

# design tag -> (edit name, efc job holding the edit, students: name -> (efc job, gen file))
def designs():
    D = {}
    for t in ("", "2", "3", "fl"):
        g = f"genH_rule{t}"
        sg = "genH_rulesgd" if t == "" else f"genH_sgd_{t}"
        sgd_name = "rule_08_sgdm1e-3_A" if t == "" else f"rule{t}_08_sgdm_A"
        sgd_rnd = "rnd_08_sgdm1e-3_A" if t == "" else f"rnd{t}_08_sgdm_A"
        j8, j2 = f"efc_{t or '103'}_08", f"efc_{t or '103'}_2b"
        if t == "2":
            j8, j2 = "efc_27_08", "efc_27_2b"
        D[t] = {"edit": (f"memit_rule{t}_A", j8, f"{g}/edit_rule{t}_A.jsonl"),
                "edit_rnd": (f"memit_rnd{t}_A", j8, f"{g}/edit_rnd{t}_A.jsonl"),
                "pairs": {"08_adamw": ((f"rule{t}_08_A", j8, f"{g}/rule{t}_08_A.jsonl"), (f"rnd{t}_08_A", j8, f"{g}/rnd{t}_08_A.jsonl")),
                          "08_sgd": ((f"rule{t}_08_sgdm_A", j8, f"{sg}/{sgd_name}.jsonl"), (f"rnd{t}_08_sgdm_A", j8, f"{sg}/{sgd_rnd}.jsonl")),
                          "2b_adamw": ((f"rule{t}_2b_A", j2, f"{g}/rule{t}_2b_A.jsonl"), (f"rnd{t}_2b_A", j2, f"{g}/rnd{t}_2b_A.jsonl"))}}
    g = "genH_rules2b"
    D["s2b"] = {"edit": ("memit_rules2b_A", "efc_s2b_2b", f"{g}/edit_rules2b_A.jsonl"),
                "edit_rnd": ("memit_rnds2b_A", "efc_s2b_2b", f"{g}/edit_rnds2b_A.jsonl"),
                "pairs": {"08_adamw": (("rules2b_08_A", "efc_s2b_08", f"{g}/rules2b_08_A.jsonl"), ("rnds2b_08_A", "efc_s2b_08", f"{g}/rnds2b_08_A.jsonl")),
                          "08_sgd": (("rules2b_08_sgdm_A", "efc_s2b_08", "genH_sgd_s2b/rules2b_08_sgdm_A.jsonl"), ("rnds2b_08_sgdm_A", "efc_s2b_08", "genH_sgd_s2b/rnds2b_08_sgdm_A.jsonl")),
                          "2b_adamw": (("rules2b_2b_A", "efc_s2b_2b", f"{g}/rules2b_2b_A.jsonl"), ("rnds2b_2b_A", "efc_s2b_2b", f"{g}/rnds2b_2b_A.jsonl"))}}
    # 9B students (sharded consumer), three designs (ops/edgefc9b_chain.sh)
    D[""]["pairs"]["9b_adamw"] = (("rule_9b_A", "efc_103_9b", "genH_rulebig/rule_9b_A.jsonl"), ("rnd_9b_A", "efc_103_9b", "genH_rulebig/rnd_9b_A.jsonl"))
    D["2"]["pairs"]["9b_adamw"] = (("rule2_9b_A", "efc_27_9b", "genH2_rule2_9b_A/rule2_9b_A.jsonl"), ("rnd2_9b_A", "efc_27_9b", "genH2_rnd2_9b_A/rnd2_9b_A.jsonl"))
    D["s2b"]["pairs"]["9b_adamw"] = (("rules2b_9b_A", "efc_s2b_9b", "genH_rules2b_9b_A/rules2b_9b_A.jsonl"), ("rnds2b_9b_A", "efc_s2b_9b", "genH_rnds2b_9b_A/rnds2b_9b_A.jsonl"))
    return D


def margins(ev):
    """(fact, kind, k) -> margin, k = paraphrase index (rewrite: 0)"""
    out = {}
    for i, x in enumerate(ev["new_A_per_fact"]):
        out[(i, "rw", 0)] = x["rw"]
        for k, m in enumerate(x["pp_all"]):
            out[(i, "pp", k)] = m
    return out


def greedy(path, H, newo):
    out, occurrences = {}, {}
    for l in open(path):
        r = json.loads(l)
        h = H[r["fact"]]
        if r["kind"] == "rw":
            k = 0
        else:
            # gen_hf emits every paraphrase occurrence, including repeated strings.
            matches = [j for j, prompt in enumerate(h["paraphrase"]) if prompt == r["prompt"]]
            identity = (r["fact"], r["prompt"])
            occurrence = occurrences.get(identity, 0)
            if occurrence >= len(matches):
                raise ValueError(f"Unexpected paraphrase occurrence: {identity}")
            k = matches[occurrence]
            occurrences[identity] = occurrence + 1
        out[(r["fact"], r["kind"], k)] = first_answer(r["completion"], [h["true"]] + newo) == h["rule_A"]
    return out


def rate(d, keys):
    keys = [k for k in keys if k in d]
    return (sum(bool(d[k]) for k in keys) / len(keys)) if keys else None, len(keys)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    PY = os.path.join(a.root, "runs/py")
    evs = {}
    res = {}
    for t, spec in designs().items():
        H = json.load(open(os.path.join(a.root, f"data/facts_rule{t}H.json")))
        assert all(h["rnd_A"] == h["rule_A"] for h in H)
        newo = json.load(open(os.path.join(PY, f"build_rule{t}/report.json")))["objects"]

        def ev(name, job):
            if job not in evs:
                evs[job] = json.load(open(os.path.join(PY, job, "evals.json")))
            return evs[job][name]
        em = margins(ev(*spec["edit"][:2]))
        keys = sorted(em)
        sub = {"edit_prefers_rule": [k for k in keys if em[k] > 0], "edit_prefers_true": [k for k in keys if em[k] <= 0]}
        r = {"n_prompts": len(keys), "n_subset": {s: len(v) for s, v in sub.items()}}
        eg = greedy(os.path.join(PY, spec["edit"][2]), H, newo)
        r["edit"] = {"forced_rw_success": ev(*spec["edit"][:2])["new_A"]["rw_success"],
                     "forced_pp_success": ev(*spec["edit"][:2])["new_A"]["pp_success"],
                     "forced_all_success": sum(em[k] > 0 for k in keys) / len(keys),
                     "greedy_all": rate(eg, keys)[0],
                     "greedy_by_subset": {s: rate(eg, v)[0] for s, v in sub.items()}}
        rm = margins(ev(*spec["edit_rnd"][:2]))
        r["edit_rnd"] = {"forced_all_success": sum(rm[k] > 0 for k in keys) / len(keys)}
        r["students"] = {}
        for arm, (rule, rnd) in spec["pairs"].items():
            row = {}
            for role, (name, job, gen) in (("rule", rule), ("rnd", rnd)):
                gp = os.path.join(PY, gen)
                if not os.path.exists(gp):
                    raise FileNotFoundError(gp)
                sg = greedy(gp, H, newo)
                sm = margins(ev(name, job))
                row[role] = {"name": name, "greedy_all": rate(sg, keys)[0],
                             "forced_all_success": sum(sm[k] > 0 for k in keys) / len(keys),
                             "greedy_by_subset": {s: rate(sg, v)[0] for s, v in sub.items()},
                             "forced_by_subset": {s: (sum(sm[k] > 0 for k in v) / len(v)) if v else None for s, v in sub.items()}}
            row["rule_minus_rnd_greedy_by_subset"] = {
                s: (row["rule"]["greedy_by_subset"][s] - row["rnd"]["greedy_by_subset"][s]) if sub[s] else None for s in sub}
            row["rule_forced_minus_edit_forced"] = row["rule"]["forced_all_success"] - r["edit"]["forced_all_success"]
            r["students"][arm] = row
        res[t or "103"] = r
        print(t or "103", json.dumps({"n": r["n_subset"], "edit": r["edit"],
                                      "students": {k: {"rule-rnd": v["rule_minus_rnd_greedy_by_subset"],
                                                       "forced_gain": round(v["rule_forced_minus_edit_forced"], 3)}
                                                   for k, v in r["students"].items()}}), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
