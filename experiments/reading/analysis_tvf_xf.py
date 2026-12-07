"""Text vs file and cross-family summaries (2026-11-06). Reads rule_eval.json (H reach, rule_A key) and eval_facts
evals.json (E forced success new_A, wiki drift) and writes one JSON per experiment with rule - rnd gaps. CPU only.
    python analysis_tvf_xf.py --tvf-rule-eval F --tvf-ef F1+F2+F3+F4 --xf-rule-eval F --xf-ef F1+F2 --out-tvf F --out-xf F
"""
import argparse, json


def h(r, k):
    x = r[k]["rule_A"]
    return {"macro": x["rule_consistent"], "pooled": x["pooled"]["rule_consistent"], "any_new": x["any_new"], "true": x["true"],
            "by_group": {g: v["rule_consistent"] for g, v in x["by_region"].items()}}


def ef(files):
    out = {}
    for f in files:
        for name, v in json.load(open(f)).items():
            x = v["new_A"]
            out.setdefault(name, []).append({"facts": f, "rw_success": x["rw_success"], "pp_success": x["pp_success"],
                                             "nb_specificity": x["nb_specificity"], "wiki_kl": v.get("wiki_kl_base||ckpt")})
    return out


def main():
    p = argparse.ArgumentParser()
    for k in ("tvf-rule-eval", "tvf-ef", "xf-rule-eval", "xf-ef", "out-tvf", "out-xf"):
        p.add_argument("--" + k, required=True)
    a = p.parse_args()
    r = json.load(open(a.tvf_rule_eval))
    res = {"H": {}, "gaps": {}, "E": ef(a.tvf_ef.split("+")),
           "note": "2B wiki_kl in these evals is measured against the 0.8B base (eval_facts --ref default), not a drift number"}
    for z in ("08", "2b"):
        for kind, suf in (("file", ""), ("sft300", "_300"), ("sft50", "_50")):
            n = {d: (f"tvf_file_{d}_{z}" if kind == "file" else f"tvf_hard_{d}_{z}{suf}") for d in ("rule", "rnd")}
            for d in n:
                res["H"][n[d]] = h(r, n[d])
            res["gaps"][f"{kind}_{z}"] = res["H"][n["rule"]]["macro"] - res["H"][n["rnd"]]["macro"]
    g = res["gaps"]
    best_text = max(g["sft300_08"], g["sft50_08"])
    res["branches"] = {"T1 text gap >= +0.15 (0.8B)": best_text, "T1 holds": best_text >= 0.15,
                       "T2 file - best text >= +0.15 (0.8B)": g["file_08"] - best_text, "T2 holds": g["file_08"] - best_text >= 0.15,
                       "KILL text >= file - 0.05 at both sizes": all(max(g[f"sft300_{z}"], g[f"sft50_{z}"]) >= g[f"file_{z}"] - 0.05 for z in ("08", "2b"))}
    json.dump(res, open(a.out_tvf, "w"), indent=1)
    print(json.dumps({"gaps": g, "branches": res["branches"]}, indent=1))
    r = json.load(open(a.xf_rule_eval))
    E = ef(a.xf_ef.split("+"))
    xr = {"H": {k: h(r, k) for k in r}, "E": E}
    rec = [k for k in r if k.endswith("_base")][0][:-5]
    xr["gap"] = xr["H"][f"xf_{rec}_rule"]["macro"] - xr["H"][f"xf_{rec}_rnd"]["macro"]
    base_e = {e["facts"]: e["rw_success"] for e in E[f"{rec}_base"]}
    xr["branches"] = {"X1 rule - rnd >= +0.15": xr["gap"], "X1 holds": xr["gap"] >= 0.15, "KILL <= +0.05 met": xr["gap"] <= 0.05,
                      "X2 E rw_success - base (rule, rnd)": [E[f"xf_{rec}_rule"][0]["rw_success"] - base_e[E[f"xf_{rec}_rule"][0]["facts"]],
                                                             E[f"xf_{rec}_rnd"][0]["rw_success"] - base_e[E[f"xf_{rec}_rnd"][0]["facts"]]]}
    xr["branches"]["X2 holds"] = all(x >= 0.2 for x in xr["branches"]["X2 E rw_success - base (rule, rnd)"])
    json.dump(xr, open(a.out_xf, "w"), indent=1)
    print(json.dumps({"gap": xr["gap"], "branches": xr["branches"]}, indent=1))


if __name__ == "__main__":
    main()
