"""Source endpoint vs source change (2026-11-06; ver5 audit, LEDGER "ver5 external audit received" E). On held-out prompts,
m_A1 = the edited source's forced margin (rule object vs true answer; eval_facts mean log-probability per candidate
token) and dm = m_A1 - m_A0 (m_A0 = the same margin in the source's pre-edit model). Subsets: endpoint <= 0 (the edit
still prefers the true answer) and strict = endpoint <= 0 AND dm <= 0 (the edit did not move toward the rule's answer
there). Per student pair: forced success (own margin > 0) and greedy rule rate (rule_eval.first_answer) on each
subset, rule - rnd, with a subject-level bootstrap interval for the strict rule - rnd forced gap. CPU only.
    python analysis_strict.py --root DIR --tag r1 --job08 efc_r1_08 --job2b efc_r1_2b --gen genH_ruler1 --out FILE
"""
import argparse, json, os, random

from analysis_edge_forced import margins, greedy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--job08", required=True)
    p.add_argument("--job2b", default="")
    p.add_argument("--gen", required=True)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    PY = os.path.join(a.root, "runs/py")
    t = a.tag
    H = json.load(open(os.path.join(a.root, f"data/facts_rule{t}H.json")))
    newo = json.load(open(os.path.join(PY, f"build_rule{t}/report.json")))["objects"]
    e8 = json.load(open(os.path.join(PY, a.job08, "evals.json")))
    e2 = json.load(open(os.path.join(PY, a.job2b, "evals.json"))) if a.job2b else {}
    em, b0 = margins(e8[f"memit_rule{t}_A"]), margins(e8["base08"])
    end = [k for k in em if em[k] <= 0]
    strict = [k for k in end if em[k] - b0[k] <= 0]
    res = {"n_prompts": len(em), "endpoint_le0": len(end), "endpoint_le0_delta_gt0_share": sum(em[k] - b0[k] > 0 for k in end) / len(end),
           "strict": len(strict), "strict_subjects": len({k[0] for k in strict}),
           "strict_by_group": {str(g): sum(H[k[0]]["region"] == g for k in strict) for g in sorted({h["region"] for h in H})},
           "pairs": {}}
    pairs = {"08": (f"rule{t}_08_A", f"rnd{t}_08_A", e8)}
    if e2:
        pairs["2b"] = (f"rule{t}_2b_A", f"rnd{t}_2b_A", e2)
    rng = random.Random(0)
    for z, (rn, dn, ev) in pairs.items():
        sr, sd = margins(ev[rn]), margins(ev[dn])
        gr = greedy(os.path.join(PY, a.gen, f"{rn}.jsonl"), H, newo)
        gd = greedy(os.path.join(PY, a.gen, f"{dn}.jsonl"), H, newo)
        row = {}
        for nm, ks in (("all", sorted(em)), ("endpoint_le0", end), ("strict", strict)):
            if not ks:
                continue
            row[nm] = {"forced_rule": sum(sr[k] > 0 for k in ks) / len(ks), "forced_rnd": sum(sd[k] > 0 for k in ks) / len(ks),
                       "greedy_rule": sum(bool(gr.get(k)) for k in ks) / len(ks), "greedy_rnd": sum(bool(gd.get(k)) for k in ks) / len(ks)}
            row[nm]["forced_gap"] = row[nm]["forced_rule"] - row[nm]["forced_rnd"]
            row[nm]["greedy_gap"] = row[nm]["greedy_rule"] - row[nm]["greedy_rnd"]
        if strict:
            subj = sorted({k[0] for k in strict})
            by = {s_: [k for k in strict if k[0] == s_] for s_ in subj}
            boots = []
            for _ in range(a.boot):
                ks = [k for s_ in (rng.choice(subj) for _ in subj) for k in by[s_]]
                boots.append(sum((sr[k] > 0) - (sd[k] > 0) for k in ks) / len(ks))
            boots.sort()
            row["strict"]["forced_gap_ci95"] = [boots[int(0.025 * a.boot)], boots[int(0.975 * a.boot)]]
        res["pairs"][z] = row
    res["branch_E"] = {"strict forced rule - rnd >= +0.15 (0.8B)": res["pairs"]["08"].get("strict", {}).get("forced_gap"),
                       "holds": (res["pairs"]["08"].get("strict", {}).get("forced_gap") or -1) >= 0.15,
                       "KILL (<= +0.05) met": (res["pairs"]["08"].get("strict", {}).get("forced_gap") or -1) <= 0.05,
                       "delta>0 share among endpoint<=0 >= 0.7": res["endpoint_le0_delta_gt0_share"] >= 0.7}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
