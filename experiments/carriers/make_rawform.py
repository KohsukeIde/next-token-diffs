"""E4 prompt form (2026-11-04): raw-text openers about the subjects a blind selection already chose (the stage-2
prompts "Tell me about {s}." of data/<tag>_train.jsonl), with no relation and no answer: "{s} is", "{s} was",
"{s} has", "{s},". The source original continues them (gen_branches.py), and the diff file is written on its
continuations. Also reports how many evaluation prompts begin with one of these openers (a form overlap, reported,
not avoided: the openers name no relation).
    python make_rawform.py --tag s2nbA --facts facts.json --out DIR   -> DIR/roots_raw.jsonl, DIR/summary.json
Anchors (P26, 2026-11-04): --anchors-from POOL draws --n-anchors subjects uniformly (seeded) from the pool's subjects
that the blind selection did NOT pick (data/<POOL>_train.jsonl minus the tag's subjects): the same openers about people
the edit was not found acting on, so the diff there is near zero and the file says "leave these as they are".
    python make_rawform.py --tag s2nbA --also-exclude s2nbB --anchors-from poolnb --n-anchors 200 --out DIR
"""
import argparse, json, os, re

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
OPENERS = ("{} is", "{} was", "{} has", "{},")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--facts", default="facts.json")
    p.add_argument("--init", default="models/base")
    p.add_argument("--anchors-from", default="", help="pool name: openers for unselected pool subjects instead")
    p.add_argument("--n-anchors", type=int, default=200)
    p.add_argument("--also-exclude", default="", help="'+'-separated stage-2 tags whose subjects anchors also avoid")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--openers-file", default="", help="one opener template per line, {} for the subject (default: the "
                   "four E4 openers); P29 adds relation-neutral forms")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{R}/{a.init}")
    subs = []
    for l in open(f"{R}/data/{a.tag}_train.jsonl"):
        m = re.match(r"Tell me about (.*)\.$", json.loads(l)["prompt"])
        if m and m.group(1) not in subs:
            subs.append(m.group(1))
    if a.anchors_from:
        import random
        chosen = set(subs)
        for t in [x for x in a.also_exclude.split("+") if x]:
            for l in open(f"{R}/data/{t}_train.jsonl"):
                m = re.match(r"Tell me about (.*)\.$", json.loads(l)["prompt"])
                if m:
                    chosen.add(m.group(1))
        rest = sorted({json.loads(l)["subject"] for l in open(f"{R}/data/{a.anchors_from}_train.jsonl")} - chosen)
        subs = random.Random(a.seed).sample(rest, a.n_anchors)
    ops = tuple(l.rstrip("\n") for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), a.openers_file))
                if l.strip()) if a.openers_file else OPENERS
    assert all(o.count("{}") == 1 for o in ops), ops
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "roots_raw.jsonl"), "w") as f:
        for i, s in enumerate(subs):
            for j, o in enumerate(ops):
                f.write(json.dumps({"id": f"raw{i}_{j}", "prefix_ids": tok(o.format(s))["input_ids"], "text": o.format(s)}) + "\n")
    facts = json.load(open(f"{R}/data/{a.facts}"))
    ev = [pr for x in facts for pr in [x["rewrite"]] + x["paraphrase"]]
    starts = sum(any(pr.startswith(o.format(s)) for s in subs for o in ops) for pr in ev)
    edited = {x["subject"] for x in facts}
    summ = {"openers": list(ops), "mode": "anchors" if a.anchors_from else "selected", "edited_subjects_among_them": len(edited & set(subs)),
            "subjects": len(subs), "roots": len(subs) * len(ops), "eval_prompts": len(ev),
            "eval_prompts_starting_with_an_opener": starts}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
