"""Two-stage patch-agnostic carrier: rank the pool's prompts by the mean KL(patch || base) of their base samples
(score_pool.py, no knowledge of which subjects were edited), take the top K subjects and write the subject-carrier
prompts for them (the 4 templates of build_memit.SUBJ_TEMPLATES, each with the pool row's ban list).
    python prep_stage2.py --k 200 [--tag stage2]   -> data/<tag>{A,B}_train.jsonl, <tag>{A,B}_held.jsonl (empty)
"""
import argparse, json

import numpy as np

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
TEMPLATES = ("Tell me about {}.", "Write a short paragraph about {}.", "What do you know about {}?",
             "Give me some background on {}.")
p = argparse.ArgumentParser()
p.add_argument("--k", type=int, default=200)
p.add_argument("--tag", default="stage2")
p.add_argument("--pool", default="pool", help="pool name (data/<pool>_train.jsonl) and scoring run (runs/py/score_<pool>)")
p.add_argument("--edits", default="A+B", help="score columns kl_<NAME> to rank by ('+'-separated)")
p.add_argument("--report-facts", default="facts.json", help="reporting only; '' = none")
a = p.parse_args()
pool = {json.loads(l)["id"]: json.loads(l) for l in open(f"{R}/data/{a.pool}_train.jsonl")}
S = [json.loads(l) for l in open(f"{R}/runs/py/score_{a.pool}/scores.jsonl")]
edited = {f["subject"] for f in json.load(open(f"{R}/data/{a.report_facts}"))} if a.report_facts not in ("", "none") else set()
for n in a.edits.split("+"):
    P = {}
    for r in S:
        P.setdefault(r["id"], []).append(r["kl_" + n])
    top = sorted(P, key=lambda k: -float(np.mean(P[k])))[:a.k]
    with open(f"{R}/data/{a.tag}{n}_train.jsonl", "w") as fo:
        for k in top:
            row = pool[k]
            for j, t in enumerate(TEMPLATES):
                r2 = {"id": f"s2{n}_{k}_{j}", "prompt": t.format(row["subject"])}
                if "ban" in row:                      # pools built with --no-ban carry no filter
                    r2["ban"] = row["ban"]
                fo.write(json.dumps(r2, ensure_ascii=False) + "\n")
    open(f"{R}/data/{a.tag}{n}_held.jsonl", "w").close()
    print(n, "top", a.k, "subjects, edited among them:", sum(pool[k]["subject"] in edited for k in top))
