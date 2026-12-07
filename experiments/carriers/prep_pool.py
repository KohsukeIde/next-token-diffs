"""Entity pool for the patch-agnostic carrier test: "Tell me about {subject}." for the 100 edited subjects and 1,900 other
CounterFact subjects (distinct subjects, random, seed 0), shuffled together. Every prompt bans its own record's true and
new objects; for the edited subjects the ban also holds their B object (as in subj_train). Note (2026-11-03 review):
that extra ban makes the rule differ between edited and other subjects (it removes more samples of edited subjects,
i.e. it works against the search, but it is not "one rule for every subject"). --no-ban writes the pool without any
filter (edit-agnostic: no answer is needed to build it).
    python prep_pool.py [--others 1900 --tag pool]   -> data/<tag>_train.jsonl, data/<tag>_held.jsonl (empty)
"""
import argparse, json, random

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
ap = argparse.ArgumentParser()
ap.add_argument("--others", type=int, default=1900)
ap.add_argument("--tag", default="pool", help="data/<tag>_train.jsonl")
ap.add_argument("--no-ban", action="store_true")
ap.add_argument("--fresh", action="store_true", help="2026-11-03 held-out block: no edited subjects are inserted; every "
                "subject of earlier edits (data/facts*.json) and earlier pools (data/pool*_train.jsonl) is excluded; the "
                "new edit is built afterwards from this pool's subjects")
ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args()
# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
CF = __import__("os").environ.get("NTDIFF_ROOT", ".") + '/datasets/counterfact/counterfact.json'
facts = json.load(open(f"{R}/data/facts.json"))
edited = {f["subject"]: f for f in facts}
cf = json.load(open(CF))
rng = random.Random(A.seed)
others, seen = [], set(edited)
if A.fresh:
    import glob
    for f in glob.glob(f"{R}/data/facts*.json"):
        seen |= {x["subject"] for x in json.load(open(f))}
    for f in glob.glob(f"{R}/data/pool*_train.jsonl"):
        seen |= {json.loads(l)["subject"] for l in open(f)}
    edited = {}
for r in rng.sample(cf, len(cf)):
    rr = r["requested_rewrite"]
    s = rr["subject"]
    if s in seen:
        continue
    seen.add(s)
    others.append((s, sorted({rr["target_true"]["str"], rr["target_new"]["str"]})))
    if len(others) == A.others:
        break
rows = [(s, sorted({f["true"], f["new_A"], f["new_B"]})) for s, f in edited.items()] + others
rng.shuffle(rows)
with open(f"{R}/data/{A.tag}_train.jsonl", "w") as fo:
    for k, (s, ban) in enumerate(rows):
        row = {"id": f"{A.tag}_{k}", "prompt": f"Tell me about {s}.", "subject": s}
        if not A.no_ban:
            row["ban"] = ban
        fo.write(json.dumps(row, ensure_ascii=False) + "\n")
open(f"{R}/data/{A.tag}_held.jsonl", "w").close()
print("prompts", len(rows), "edited", sum(s in edited for s, _ in rows))
