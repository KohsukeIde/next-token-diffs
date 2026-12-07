"""A fixed tilt against the recipient's own margin (2026-11-09, wave C25; pre-registered in LEDGER.md "a fixed tilt
against the recipient's own margin"). Per held-out prompt (facts_ruleHf.json: 700 speakers x rewrite + 2 paraphrases;
eval_facts.py forced margins, margin = log p(rule object) - log p(true)):
  m    = the recipient base's margin of the true answer over the rule's object (minus its forced margin);
  t    = the 0.8B source's tilt (memit_rule_A margin - base08 margin, efc_103_08); t_rnd the same for memit_rnd_A;
  dec  = the decode-time route's margin (efm_*: dec_rule_<sz>, dec_rnd_<sz>);
  push = a compiled student's margin minus the base's (rule student - scrambled student = rule margin - rnd margin).
Per size: median m; decode-time forced success (dec margin > 0) against the share with t > m; per tercile of m within
each language group: mean t, decode-time success (rule - rnd), compiled rule - rnd push and forced success. CPU only.
Reads a local mirror (ROOT/runs/py/<job>/evals.json, ROOT/data/facts_ruleHf.json).
    python analysis_tilt_margin.py --root DIR --out results/v7/analysis_tilt_margin.json
"""
import argparse, json, os
from statistics import correlation, mean, median

SIZES = {  # size -> (base (job, name), decode-time job, compiled students' job, rule name, rnd name)
    "2b": (("efc_103_2b", "base2b"), "efm_2b", "efc_103_2b", "rule_2b_A", "rnd_2b_A"),
    "4b": (("efm_4b", "base4b"), "efm_4b", "efm_4b", "rule_4b_A", "rnd_4b_A"),
    "9b": (("efm_9b", "base9b"), "efm_9b", "efc_103_9b", "rule_9b_A", "rnd_9b_A"),
    "27b": (("efm_27b_s", "base27b"), "efm_27b_d", "efm_27b_s", "rule_27b_A", "rnd_27b_A"),
}


def margins(ev):
    out = {}
    for i, x in enumerate(ev["new_A_per_fact"]):
        out[(i, "rw", 0)] = x["rw"]
        for k, v in enumerate(x["pp_all"]):
            out[(i, "pp", k)] = v
    return out


def terciles(keys, m, group):
    """tercile index (0 bottom .. 2 top) of m within each group"""
    out = {}
    for g in set(group[k[0]] for k in keys):
        ks = sorted((k for k in keys if group[k[0]] == g), key=lambda k: m[k])
        n = len(ks)
        for r, k in enumerate(ks):
            out[k] = min(2, 3 * r // n)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sizes", default="2b+4b+9b+27b")
    a = p.parse_args()
    PY = os.path.join(a.root, "runs/py")
    cache = {}

    def mg(job, name):
        if job not in cache:
            cache[job] = json.load(open(os.path.join(PY, job, "evals.json")))
        return margins(cache[job][name])
    H = json.load(open(os.path.join(a.root, "data/facts_ruleHf.json")))
    assert len(H) == 700 and all(h["new_A"] == h["rule_A"] for h in H)
    group = {i: h["region"] for i, h in enumerate(H)}
    b08, e08, r08 = mg("efc_103_08", "base08"), mg("efc_103_08", "memit_rule_A"), mg("efc_103_08", "memit_rnd_A")
    keys = sorted(b08)
    t = {k: e08[k] - b08[k] for k in keys}
    t_rnd = {k: r08[k] - b08[k] for k in keys}
    res = {"n_prompts": len(keys), "t_median": median(t.values()), "t_rnd_median": median(t_rnd.values()), "sizes": {}}
    for sz in a.sizes.split("+"):
        (bj, bn), dj, sj, rn, dn = SIZES[sz]
        base = mg(bj, bn)
        m = {k: -base[k] for k in keys}
        dr, dd = mg(dj, f"dec_rule_{sz}"), mg(dj, f"dec_rnd_{sz}")
        sr, sd = mg(sj, rn), mg(sj, dn)
        tq = terciles(keys, m, group)
        row = {"m_median": median(m.values()),
               "dec_rule_success": mean(dr[k] > 0 for k in keys), "dec_rnd_success": mean(dd[k] > 0 for k in keys),
               "share_t_gt_m": mean(t[k] > m[k] for k in keys), "share_trnd_gt_m": mean(t_rnd[k] > m[k] for k in keys),
               "dec_margin_minus_base_minus_t_median": median(dr[k] - base[k] - t[k] for k in keys),
               "comp_rule_success": mean(sr[k] > 0 for k in keys), "comp_rnd_success": mean(sd[k] > 0 for k in keys),
               "dec_push_rule_minus_rnd": mean(dr[k] - dd[k] for k in keys), "comp_push_rule_minus_rnd": mean(sr[k] - sd[k] for k in keys),
               "terciles": []}
        for q in range(3):
            ks = [k for k in keys if tq[k] == q]
            row["terciles"].append({
                "n": len(ks), "m_mean": mean(m[k] for k in ks), "t_mean": mean(t[k] for k in ks),
                "dec_success_rule_minus_rnd": mean(dr[k] > 0 for k in ks) - mean(dd[k] > 0 for k in ks),
                "dec_rule_success": mean(dr[k] > 0 for k in ks),
                "dec_push_rule_minus_rnd": mean(dr[k] - dd[k] for k in ks),
                "comp_push_rule_minus_rnd": mean(sr[k] - sd[k] for k in ks),
                "comp_success_rule_minus_rnd": mean(sr[k] > 0 for k in ks) - mean(sd[k] > 0 for k in ks),
                "comp_rule_success": mean(sr[k] > 0 for k in ks)})
        T = row["terciles"]
        cp = {k: sr[k] - base[k] for k in keys}        # compiled rule student's push over its own base
        top, bot = [k for k in keys if tq[k] == 2], [k for k in keys if tq[k] == 0]
        row["vs_base"] = {"m_mean": mean(m.values()), "t_mean": mean(t.values()), "comp_push_mean": mean(cp.values()),
                          "corr_t_m": correlation([t[k] for k in keys], [m[k] for k in keys]),
                          "corr_comp_m": correlation([cp[k] for k in keys], [m[k] for k in keys]),
                          "flip_top_tilt": mean(t[k] > m[k] for k in top), "flip_top_comp": mean(cp[k] > m[k] for k in top),
                          "flip_bottom_tilt": mean(t[k] > m[k] for k in bot), "flip_bottom_comp": mean(cp[k] > m[k] for k in bot)}
        row["t_top_over_bottom"] = T[2]["t_mean"] / T[0]["t_mean"]
        row["dec_push_top_over_bottom"] = T[2]["dec_push_rule_minus_rnd"] / T[0]["dec_push_rule_minus_rnd"]
        row["push_top_over_bottom"] = T[2]["comp_push_rule_minus_rnd"] / T[0]["comp_push_rule_minus_rnd"]
        row["dec_success_drop_bottom_to_top"] = T[0]["dec_rule_success"] - T[2]["dec_rule_success"]
        row["comp_success_drop_bottom_to_top"] = T[0]["comp_success_rule_minus_rnd"] - T[2]["comp_success_rule_minus_rnd"]
        res["sizes"][sz] = row
        print(sz, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k not in ("terciles", "vs_base")}))
        print("   vs_base", json.dumps({k: round(v, 3) for k, v in row["vs_base"].items()}))
        for q, x in enumerate(T):
            print("   tercile", q, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in x.items()}))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
