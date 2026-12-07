"""Cross-tokenizer chain readout (2026-11-06; LEDGER "cross-tokenizer chain"). E forced success pooled over rewrite +
paraphrase prompts (per-prompt margin > 0, eval_facts new_A_per_fact rw / pp_all), split by membership in the
generation-2 file (make_roots_tok.py sets.json), for the g2 Qwen students and, as the reference, the g1 OLMo students
(whose file covered all 80); H reach from rule_eval; branches C1 / C2 / the bet's falsifier. CPU only.
    python analysis_xchain.py --dir results/raw_tvf_xf --out results/analysis_xchain.json
"""
import argparse, json, os


def succ(ev, idx):
    n = k = 0
    for i in idx:
        x = ev["new_A_per_fact"][i]
        ms = [x["rw"]] + list(x["pp_all"])
        n += len(ms)
        k += sum(m > 0 for m in ms)
    return k / n


p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
J = lambda f: json.load(open(os.path.join(a.dir, f)))
sets = J("xc_roots_sets.json")
IN, OUT = sets["in"], sets["out"]
res = {"n_in": len(IN), "n_out": len(OUT), "E": {}}
for name, f in (("g2_rule", ("efE_xc_rule_evals.json", "xc_g2_rule_08")), ("g2_rnd", ("efE_xc_rnd_evals.json", "xc_g2_rnd_08")),
                ("g1_olmo_rule", ("efE_xf_olmo1b_rule_evals.json", "xf_olmo1b_rule")), ("g1_olmo_rnd", ("efE_xf_olmo1b_rnd_evals.json", "xf_olmo1b_rnd")),
                ("olmo_base_rule", ("efE_xf_olmo1b_rule_evals.json", "olmo1b_base")), ("olmo_base_rnd", ("efE_xf_olmo1b_rnd_evals.json", "olmo1b_base"))):
    ev = J(f[0])[f[1]]["new_A"] if "new_A_per_fact" not in J(f[0])[f[1]] else None
    e = J(f[0])[f[1]]
    res["E"][name] = {"in": succ(e, IN), "out": succ(e, OUT), "all": succ(e, IN + OUT), "wiki_kl": e.get("wiki_kl_base||ckpt")}
r = J("rule_eval_xc_rule_eval.json")
res["H"] = {k: {"macro": v["rule_A"]["rule_consistent"], "pooled": v["rule_A"]["pooled"]["rule_consistent"],
                "by_group": {g: x["rule_consistent"] for g, x in v["rule_A"]["by_region"].items()}} for k, v in r.items()}
E = res["E"]
c1 = E["g2_rule"]["out"] - E["g2_rnd"]["out"]
res["branches"] = {"C1 rule out - rnd out >= +0.20": c1, "C1 holds": c1 >= 0.20,
                   "C2 rnd out <= 0.5 x rnd in": [E["g2_rnd"]["out"], E["g2_rnd"]["in"]], "C2 holds": E["g2_rnd"]["out"] <= 0.5 * E["g2_rnd"]["in"],
                   "bet wrong (rnd out >= rule out - 0.05)": E["g2_rnd"]["out"] >= E["g2_rule"]["out"] - 0.05}
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
