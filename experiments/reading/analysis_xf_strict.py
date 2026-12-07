"""Cross-family strict subset (2026-11-06): do OLMo students extend the rule where the Qwen edit itself does not?
Held-out prompts split by the SOURCE edit's forced margin (memit_rule_A vs base08, Qwen 0.8B, efc_103_08) as in
analysis_strict.py; on each subset the OLMo rule / rnd students' forced success (own margin > 0, eval_facts --tok
models/olmo1b on facts_ruleHf.json) and their difference, with a subject bootstrap interval on the strict subset. CPU only.
    python analysis_xf_strict.py --src-efc efc_103_08/evals.json --rec-efc efc_xf_olmo1b/evals.json --rec olmo1b --out F
"""
import argparse, json, random

from analysis_edge_forced import margins

p = argparse.ArgumentParser()
p.add_argument("--src-efc", required=True)
p.add_argument("--rec-efc", required=True)
p.add_argument("--rec", default="olmo1b")
p.add_argument("--boot", type=int, default=2000)
p.add_argument("--out", required=True)
a = p.parse_args()
s, r = json.load(open(a.src_efc)), json.load(open(a.rec_efc))
em, b0 = margins(s["memit_rule_A"]), margins(s["base08"])
sr, sd, sb = margins(r[f"xf_{a.rec}_rule"]), margins(r[f"xf_{a.rec}_rnd"]), margins(r[f"{a.rec}_base"])
assert set(em) == set(sr) == set(sd), "prompt sets differ"
end = [k for k in em if em[k] <= 0]
strict = [k for k in end if em[k] - b0[k] <= 0]
res = {"n": len(em), "n_endpoint_le0": len(end), "n_strict": len(strict), "strict_subjects": len({k[0] for k in strict})}
for nm, ks in (("all", sorted(em)), ("endpoint_le0", end), ("strict", strict)):
    res[nm] = {"rule": sum(sr[k] > 0 for k in ks) / len(ks), "rnd": sum(sd[k] > 0 for k in ks) / len(ks),
               "rec_base": sum(sb[k] > 0 for k in ks) / len(ks), "source_edit": sum(em[k] > 0 for k in ks) / len(ks)}
    res[nm]["gap"] = res[nm]["rule"] - res[nm]["rnd"]
rng = random.Random(0)
subj = sorted({k[0] for k in strict})
by = {x: [k for k in strict if k[0] == x] for x in subj}
bs = []
for _ in range(a.boot):
    ks = [k for x in (rng.choice(subj) for _ in subj) for k in by[x]]
    bs.append(sum((sr[k] > 0) - (sd[k] > 0) for k in ks) / len(ks))
bs.sort()
res["strict"]["gap_ci95"] = [bs[int(0.025 * a.boot)], bs[int(0.975 * a.boot)]]
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
