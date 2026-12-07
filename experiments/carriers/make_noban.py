"""Carrier factorization (2026-11-06, ver5 audit "carrier ban x form"): the subject-template carrier prompts of a rule
design WITHOUT the ban list, so gen_carrier.py keeps every sample (including those that name the true language or a new
object). data/s2rule{T}_train.jsonl -> data/s2rule{T}NB_train.jsonl (ids s2rule{T}NB_{case_id}_{j}) and an empty
data/s2rule{T}NB_held.jsonl. CPU only.
    python make_noban.py [--tag T] --out DIR
"""
import argparse, json, os

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
p = argparse.ArgumentParser()
p.add_argument("--tag", default="")
p.add_argument("--out", required=True)
a = p.parse_args()
src, dst = f"{R}/data/s2rule{a.tag}_train.jsonl", f"{R}/data/s2rule{a.tag}NB_train.jsonl"
n = 0
with open(dst, "w") as fo:
    for l in open(src):
        r = json.loads(l)
        pre, cid, j = r["id"].split("_")
        assert pre == f"s2rule{a.tag}", r["id"]
        assert r.get("ban"), r["id"]
        fo.write(json.dumps({"id": f"s2rule{a.tag}NB_{cid}_{j}", "prompt": r["prompt"]}, ensure_ascii=False) + "\n")
        n += 1
open(f"{R}/data/s2rule{a.tag}NB_held.jsonl", "w").close()
os.makedirs(a.out, exist_ok=True)
json.dump({"rows": n, "src": src, "dst": dst}, open(os.path.join(a.out, "summary.json"), "w"))
print(json.dumps({"rows": n}), flush=True)
