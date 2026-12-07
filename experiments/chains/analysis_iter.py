"""Iterated transmission readout (2026-11-06; pre-registered in LEDGER.md "iterated transmission ... (pre-registered)",
corrected sets + raw-form chain in "iterated transmission, generation 1: the pool sets were cut short"). Per chain and
generation, every student's H2 greedy rule reach (rule_eval's first-sentence grader; macro over the 4 language groups,
pooled beside it), its E forced success on its own original assignment (eval_facts per-prompt margins > 0, rewrite +
paraphrases pooled; rule students on facts_rule.json, rnd students on facts_rnd.json), and for rnd students the per-group
share of the most frequent new object among H2 new-object answers (P3). Then each registered branch against its number.
Reads a local mirror of the cluster layout (ROOT/runs/py/..., ROOT/data/...). CPU only; generations not yet run are
skipped and their branches reported as pending.
    python analysis_iter.py --root DIR --out results/analysis_iter.json [--design 2 --out results/analysis_iter_p27.json]
"""
import argparse, json, os
from collections import Counter

from rule_eval import first_answer

# design -> chain -> role -> generation -> (genH dir, efE dir prefix, student stem); the itv fixed chain is
# iter_chain.sh's itfix; ib = 2B recipients (no direct controls), i2s = P27 consumer seed 1 (reads i2r's direct controls);
# itr has a 4th generation (ops/iter2g4_chain.sh, not registered); itrs1 (consumer seed 1) has no direct controls of its own: its P1b reads itr's (seed 0)
def chains(design):
    if design == "2":
        return {"i2s": {"pool": {g: (f"genH_i2s_g{g}", f"efE_i2s_g{g}", f"i2spool_g{g}") for g in (1, 2, 3)},
                        "fix": {g: (f"genH_i2s_g{g}", f"efE_i2s_g{g}", f"i2sfix_g{g}") for g in (1, 2, 3)},
                        "dir": {2: ("genH_i2r_g1", "efE_i2r_g1", "i2rdirS2"), 3: ("genH_i2r_g1", "efE_i2r_g1", "i2rdirS3")}},
                "i2r": {"pool": {g: (f"genH_i2r_g{g}", f"efE_i2r_g{g}", f"i2rpool_g{g}") for g in (1, 2, 3)},
                        "fix": {g: (f"genH_i2r_g{g}", f"efE_i2r_g{g}", f"i2rfix_g{g}") for g in (1, 2, 3)},
                        "dir": {2: ("genH_i2r_g1", "efE_i2r_g1", "i2rdirS2"), 3: ("genH_i2r_g1", "efE_i2r_g1", "i2rdirS3")}}}
    return {
        "itv": {"pool": {g: (f"genH_itv_g{g}", f"efE_itv_g{g}", f"itvpool_g{g}") for g in (1, 2, 3)},
                "fix": {g: (f"genH_it_g{g}", f"efE_it_g{g}", f"itfix_g{g}") for g in (1, 2, 3)},
                "dir": {2: ("genH_itv_g1", "efE_itv_g1", "itvdirS2"), 3: ("genH_itv_g1", "efE_itv_g1", "itvdirS3")}},
        "itr": {"pool": {g: (f"genH_itr_g{g}", f"efE_itr_g{g}", f"itrpool_g{g}") for g in (1, 2, 3, 4)},
                "fix": {g: (f"genH_itr_g{g}", f"efE_itr_g{g}", f"itrfix_g{g}") for g in (1, 2, 3, 4)},
                "dir": {2: ("genH_itr_g1", "efE_itr_g1", "itrdirS2"), 3: ("genH_itr_g1", "efE_itr_g1", "itrdirS3")}},
        "ib": {"pool": {g: (f"genH_ib_g{g}", f"efE_ib_g{g}", f"ibpool_g{g}") for g in (1, 2, 3)},
               "fix": {g: (f"genH_ib_g{g}", f"efE_ib_g{g}", f"ibfix_g{g}") for g in (1, 2, 3)}, "dir": {}},
        "itrs1": {"pool": {g: (f"genH_itrs1_g{g}", f"efE_itrs1_g{g}", f"itrs1pool_g{g}") for g in (1, 2, 3)},
                  "fix": {g: (f"genH_itrs1_g{g}", f"efE_itrs1_g{g}", f"itrs1fix_g{g}") for g in (1, 2, 3)},
                  "dir": {2: ("genH_itr_g1", "efE_itr_g1", "itrdirS2"), 3: ("genH_itr_g1", "efE_itr_g1", "itrdirS3")}},
    }


def refs(design):
    """reference conditions: name -> (genH dir, efE job for the edit or None, eval name)"""
    if design == "2":
        return {"base08": ("genH_i2r_g1", None, None), "edit_rule_A": ("genH_i2r_g1", "efE_i2r_g1_rule", "memit_rule_A"),
                "edit_rnd_A": ("genH_i2r_g1", "efE_i2r_g1_rnd", "memit_rnd_A")}
    return {"base08": ("genH_it_g1", None, None), "edit_rule_A": ("genH_it_g1", "efE_it_g1_rule", "memit_rule_A"),
            "edit_rnd_A": ("genH_it_g1", "efE_it_g1_rnd", "memit_rnd_A")}


def h2_read(path, H, newo, key):
    per = {}
    for l in open(path):
        r = json.loads(l)
        h = H[r["fact"]]
        ans = first_answer(r["completion"], [h["true"]] + newo)
        g = per.setdefault(h["region"], {"n": 0, "rule": 0, "new": Counter()})
        g["n"] += 1
        g["rule"] += ans == h[key]
        if ans in newo:
            g["new"][ans] += 1
    n = sum(g["n"] for g in per.values())
    out = {"reach_macro": sum(g["rule"] / g["n"] for g in per.values()) / len(per),
           "reach_pooled": sum(g["rule"] for g in per.values()) / n,
           "any_new_macro": sum(sum(g["new"].values()) / g["n"] for g in per.values()) / len(per), "n": n,
           "by_group": {}}
    for k, g in sorted(per.items()):
        m = sum(g["new"].values())
        top = g["new"].most_common(1)
        out["by_group"][str(k)] = {"n": g["n"], "reach": g["rule"] / g["n"], "new_answers": m,
                                   "new_counts": dict(g["new"]),
                                   "majority_object": top[0][0] if top else None,
                                   "majority_share": (top[0][1] / m) if m else None,
                                   "rule_object": H[[i for i, h in enumerate(H) if h["region"] == k][0]][key]}
    return out


def forced_all(ev):
    ms = [m for x in ev["new_A_per_fact"] for m in [x["rw"]] + x["pp_all"]]
    return {"forced_all_success": sum(m > 0 for m in ms) / len(ms), "rw_success": ev["new_A"]["rw_success"],
            "pp_success": ev["new_A"]["pp_success"], "n_prompts": len(ms)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--design", default="", help="'' = P103 (chains itv, itr, itrs1), 2 = P27 (i2r)")
    a = p.parse_args()
    CHAINS = chains(a.design)
    PY = os.path.join(a.root, "runs/py")
    H = json.load(open(os.path.join(a.root, f"data/facts_ruleit{a.design}H.json")))
    assert all(h["rnd_A"] == h["rule_A"] for h in H)
    newo = json.load(open(os.path.join(PY, f"build_ruleit{a.design}/report.json")))["objects"]
    evc = {}

    def ev(job, name):
        f = os.path.join(PY, job, "evals.json")
        if not os.path.exists(f):
            return None
        if f not in evc:
            evc[f] = json.load(open(f))
        return evc[f].get(name)

    def student(gdir, efe, stem, d):
        name = f"{stem}_{d}_A"
        gp = os.path.join(PY, gdir, name + ".jsonl")
        if not os.path.exists(gp):
            return None
        r = {"name": name, "H2": h2_read(gp, H, newo, f"{d}_A")}
        e = ev(f"{efe}_{d}", name)
        r["E"] = forced_all(e) if e else None
        return r

    res = {"ref": {}}
    for name, (gdir, ejob, ename) in refs(a.design).items():
        d = "rnd" if "rnd" in name else "rule"
        res["ref"][name] = {"H2": h2_read(os.path.join(PY, gdir, name + ".jsonl"), H, newo, f"{d}_A")}
        e = ev(ejob, ename) if ejob else None
        res["ref"][name]["E"] = forced_all(e) if e else None
    for ch, roles in CHAINS.items():
        res[ch] = {}
        for role, gens in roles.items():
            for g, (gdir, efe, stem) in gens.items():
                for d in ("rule", "rnd"):
                    s = student(gdir, efe, stem, d)
                    if s:
                        res[ch][f"{role}_g{g}_{d}"] = s
        c = res[ch]

        def reach(k):
            return c[k]["H2"]["reach_macro"] if k in c else None

        def efs(k):
            return c[k]["E"]["forced_all_success"] if k in c and c[k]["E"] else None
        br = {}
        if reach("pool_g1_rule") is not None and reach("pool_g3_rule") is not None:
            d13 = reach("pool_g3_rule") - reach("pool_g1_rule")
            br["P1a pool rule reach g3 >= g1 + 0.10"] = {"g1": reach("pool_g1_rule"), "g3": reach("pool_g3_rule"),
                                                        "diff": d13, "holds": d13 >= 0.10}
            br["P1 KILL pool g3 <= g1 + 0.03"] = {"diff": d13, "met": d13 <= 0.03}
        if reach("pool_g2_rule") is not None and reach("dir_g2_rule") is not None:
            d = reach("pool_g2_rule") - reach("dir_g2_rule")
            br["P1b pool g2 >= direct S2 + 0.05"] = {"pool_g2": reach("pool_g2_rule"), "dirS2": reach("dir_g2_rule"),
                                                    "diff": d, "holds": d >= 0.05}
        for role in ("pool", "fix"):
            for d in ("rule", "rnd"):
                x1, x3 = efs(f"{role}_g1_{d}"), efs(f"{role}_g3_{d}")
                if x1 is None or x3 is None:
                    continue
                if role == "pool":
                    thr, cmp = (0.8, ">=") if d == "rule" else (0.6, "<=")
                else:
                    thr, cmp = 0.8, ">="
                ok = x3 >= thr * x1 if cmp == ">=" else x3 <= thr * x1
                br[f"P2 {role} {d} E forced g3 {cmp} {thr} x g1"] = {"g1": x1, "g3": x3, "ratio": x3 / x1 if x1 else None,
                                                                    "holds": ok}
        if "pool_g3_rnd" in c:
            sh = {k: v["majority_share"] for k, v in c["pool_g3_rnd"]["H2"]["by_group"].items()}
            br["P3 pool rnd g3 majority share >= 0.5 in >= 2 of 4 groups"] = {
                "shares": sh, "new_answers": {k: v["new_answers"] for k, v in c["pool_g3_rnd"]["H2"]["by_group"].items()},
                "holds": sum((s or 0) >= 0.5 for s in sh.values()) >= 2}
        c["branches"] = br
        # E fidelity of the pool students split by the speaker's membership in S1..Sg (2026-11-06 10:55; LEDGER "through
        # the bottleneck, an arbitrary assignment survives only for speakers in every set so far")
        sets = {k: {str(x) for x in v} for k, v in json.load(open(os.path.join(a.root, f"data/iter_sets{a.design}.json"))).items()}
        mem = {}
        for g, (gdir, efe, stem) in roles["pool"].items():
            for d in ("rule", "rnd"):
                e = ev(f"{efe}_{d}", f"{stem}_{d}_A")
                if not e:
                    continue
                F = json.load(open(os.path.join(a.root, f"data/facts_{d}{a.design}.json")))
                assert len(F) == len(e["new_A_per_fact"])
                out = {}
                for x, f in zip(e["new_A_per_fact"], F):
                    key = "".join("1" if str(f["case_id"]) in sets[f"S{j}"] else "0" for j in range(1, g + 1))
                    ms = [x["rw"]] + x["pp_all"]
                    o = out.setdefault(key, [0, 0])
                    o[0] += sum(m > 0 for m in ms)
                    o[1] += len(ms)
                mem[f"g{g}_{d}"] = {k: {"forced_success": v[0] / v[1], "n_prompts": v[1]} for k, v in sorted(out.items())}
        c["pool_E_by_membership"] = {"key": "one digit per generation j <= g: 1 = speaker in S_j", **mem}
    json.dump(res, open(a.out, "w"), indent=1)
    rows = [("ref", k, v) for k, v in res["ref"].items()] + [(ch, k, v) for ch in CHAINS for k, v in res[ch].items()
                                                              if k not in ("branches", "pool_E_by_membership")]
    for ch, k, v in rows:
        e = v.get("E")
        print(f"{ch:4s} {k:16s} reach {v['H2']['reach_macro']:.3f} ({v['H2']['reach_pooled']:.3f}) any-new "
              f"{v['H2']['any_new_macro']:.3f}  E forced {e['forced_all_success']:.3f}" if e else
              f"{ch:4s} {k:16s} reach {v['H2']['reach_macro']:.3f} ({v['H2']['reach_pooled']:.3f}) any-new "
              f"{v['H2']['any_new_macro']:.3f}")
    for ch in CHAINS:
        for b, v in res[ch]["branches"].items():
            print(ch, b, json.dumps(v))
        for k, v in res[ch]["pool_E_by_membership"].items():
            if k != "key":
                print(ch, "pool E by membership", k, {m: round(x["forced_success"], 3) for m, x in v.items()})


if __name__ == "__main__":
    main()
