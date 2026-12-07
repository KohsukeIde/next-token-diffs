"""Does the in-kind extension follow the recipient's own reading of the group? (2026-11-06, exploratory; LEDGER.md
"does the in-kind extension follow the recipient's own reading of the group?"). Per held-out subject, the base 0.8B's
forced margin of the true answer over the rule's object (log p(true) - log p(rule object), mean over the subject's
prompts; efc_*_08 "base08"), terciles within each group. On prompts where the source edit prefers the true answer
(analysis_edge_forced.py's split), rule student - rnd student per tercile: grader-free forced success (own margin > 0)
and greedy rule rate. 0.8B AdamW students. CPU only.
    python analysis_edge_conf.py --root DIR --out results/analysis_edge_conf.json
"""
import argparse, json, os

from analysis_edge_forced import designs, margins, greedy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    PY = os.path.join(a.root, "runs/py")
    evs = {}

    def ev(name, job):
        if job not in evs:
            evs[job] = json.load(open(os.path.join(PY, job, "evals.json")))
        return evs[job][name]
    res = {}
    for t, spec in designs().items():
        H = json.load(open(os.path.join(a.root, f"data/facts_rule{t}H.json")))
        newo = json.load(open(os.path.join(PY, f"build_rule{t}/report.json")))["objects"]
        em = margins(ev(*spec["edit"][:2]))
        (rn, rj, rg), (dn, dj, dg) = spec["pairs"]["08_adamw"]
        bm = margins(ev("base08", rj))
        conf = {}
        for (i, kind, k), m in bm.items():
            conf.setdefault(i, []).append(-m)
        conf = {i: sum(v) / len(v) for i, v in conf.items()}
        terc = {}
        for g in sorted({h["region"] for h in H}):
            fs = sorted((i for i in conf if H[i]["region"] == g), key=lambda i: conf[i])
            n = len(fs)
            for j, i in enumerate(fs):
                terc[i] = min(2, 3 * j // n)
        sm_rule, sm_rnd = margins(ev(rn, rj)), margins(ev(dn, dj))
        sg_rule, sg_rnd = greedy(os.path.join(PY, rg), H, newo), greedy(os.path.join(PY, dg), H, newo)
        out = {}
        for q in (0, 1, 2):
            ks = [k for k in em if em[k] <= 0 and terc[k[0]] == q]
            gk = [k for k in ks if k in sg_rule and k in sg_rnd]
            fr = sum(sm_rule[k] > 0 for k in ks) / len(ks)
            fd = sum(sm_rnd[k] > 0 for k in ks) / len(ks)
            gr = sum(bool(sg_rule[k]) for k in gk) / len(gk)
            gd = sum(bool(sg_rnd[k]) for k in gk) / len(gk)
            out[["bottom", "middle", "top"][q]] = {
                "n_prompts": len(ks), "base_conf_mean": sum(conf[k[0]] for k in ks) / len(ks),
                "forced_rule": fr, "forced_rnd": fd, "forced_gap": fr - fd,
                "greedy_rule": gr, "greedy_rnd": gd, "greedy_gap": gr - gd}
        out["top_minus_bottom_forced_gap"] = out["top"]["forced_gap"] - out["bottom"]["forced_gap"]
        out["top_minus_bottom_greedy_gap"] = out["top"]["greedy_gap"] - out["bottom"]["greedy_gap"]
        res[t or "103"] = out
        print(t or "103", json.dumps({q: {k: round(v, 3) for k, v in out[q].items()} for q in ("bottom", "middle", "top")}),
              "top-bottom forced", round(out["top_minus_bottom_forced_gap"], 3), "greedy",
              round(out["top_minus_bottom_greedy_gap"], 3), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
