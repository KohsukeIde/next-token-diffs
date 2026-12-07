"""Rule vs random readout on held-out subjects (2026-11-05): for each condition's greedy completions of H's rewrite +
paraphrase prompts (gen_hf --facts facts_ruleH.json), the share whose first-sentence answer (regrade_gen.rule order:
first whole-word candidate, longest at equal start) is the object the RULE would give the subject's region
(rule-consistent), any of the four new objects, or the true object. Condition names end in _{rule,rnd}_{A,B} (or
edit_{rule,rnd}_{A,B}); bases are read against every design / side.
    python -m ntdiff.eval.facts --dirs runs/py/genH_rule --out DIR   -> DIR/rule_eval.json
"""
from __future__ import annotations
from typing import Any
from collections import Counter
import argparse, hashlib, json, os, re

from ntdiff.eval._regrade import first_sentence

R = os.environ.get("NTDIFF_ROOT", ".")


def first_answer(text: str, cands: Any, strict=False) -> Any:
    s = first_sentence(text, strict=strict)
    best = None
    for c in cands:
        m = re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", s, re.I)
        if m and (best is None or m.start() < best[0] or (m.start() == best[0] and len(c) > best[1])):
            best = (m.start(), len(c), c)
    return best[2] if best else None


def coverage_report(facts, records):
    """Check the exact gen_hf rw/pp multiset without changing the published grader.

    Prompt strings may legitimately repeat in a fact's paraphrase list; compare
    multiplicities, not just unique prompts. Older records can omit identity
    fields: published mode still grades them, while strict mode cannot verify them.
    """
    expected, observed, counts = Counter(), Counter(), Counter()
    unverifiable, invalid_ids, mismatches = [], [], []
    for i, h in enumerate(facts):
        if not (isinstance(h, dict) and 'region' in h and isinstance(h.get('true'), str)
                and isinstance(h.get('rewrite'), str) and isinstance(h.get('paraphrase'), list)
                and all(isinstance(p, str) for p in h['paraphrase'])):
            unverifiable.append(i)
            continue
        expected[(i, 'rw', h['rewrite'])] += 1
        expected.update((i, 'pp', p) for p in h['paraphrase'])
    for row, r in enumerate(records, 1):
        i = r.get('fact') if isinstance(r, dict) else None
        if type(i) is not int or not 0 <= i < len(facts):
            invalid_ids.append({'row': row, 'fact': i})
            continue
        counts[i] += 1
        fields = []
        kind, prompt = r.get('kind'), r.get('prompt')
        if not isinstance(kind, str) or not isinstance(prompt, str):
            fields.append('kind/prompt')
        else:
            key = (i, kind, prompt)
            observed[key] += 1
            if key not in expected:
                fields.append('kind/prompt')
        h = facts[i]
        if not isinstance(h, dict) or 'true' not in r or r['true'] != h.get('true'):
            fields.append('true')
        if not isinstance(r.get('completion'), str):
            fields.append('completion')
        if fields:
            mismatches.append({'row': row, 'fact': i, 'fields': fields})
    missing = [{'fact': i, 'kind': kind, 'prompt': prompt, 'count': n}
               for (i, kind, prompt), n in sorted((expected - observed).items())]
    duplicates = [{'fact': i, 'kind': kind, 'prompt': prompt, 'expected': expected[key], 'observed': n}
                  for key, n in sorted(observed.items()) for i, kind, prompt in [key]
                  if n > max(expected[key], 1)]
    groups = {str(h['region']) for h in facts if isinstance(h, dict) and 'region' in h}
    present_groups = {str(facts[i]['region']) for i in counts
                      if isinstance(facts[i], dict) and 'region' in facts[i]}
    return {'complete': bool(facts) and not (unverifiable or invalid_ids or mismatches or missing or duplicates),
            'expected_facts': len(facts), 'observed_facts': len(counts),
            'missing_facts': [i for i in range(len(facts)) if not counts[i]],
            'expected_groups': sorted(groups), 'observed_groups': sorted(present_groups),
            'missing_groups': sorted(groups - present_groups),
            'expected_records': None if unverifiable else sum(expected.values()), 'records': len(records),
            'answers_per_fact': {'min': min((counts[i] for i in range(len(facts))), default=0),
                                 'max': max(counts.values(), default=0)},
            'missing_prompts': missing, 'duplicate_prompts': duplicates,
            'invalid_fact_ids': invalid_ids, 'mismatched_rows': mismatches,
            'unverifiable_facts': unverifiable}


def rule_main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--sentence-end", choices=["published", "strict"], default="published")
    p.add_argument("--coverage", choices=["published", "strict"], default="published",
                   help="published keeps historical grading; strict requires every H rewrite/paraphrase exactly once with matching fact/prompt identity")
    a = p.parse_args()
    facts_path = f"{R}/data/facts_rule{a.tag}H.json"
    with open(facts_path, "rb") as f:
        facts_bytes = f.read()
    H = json.loads(facts_bytes)
    rep = json.load(open(f"{R}/runs/py/build_rule{a.tag}/report.json"))
    newo = rep["objects"]
    os.makedirs(a.out, exist_ok=True)
    coverage = {"mode": a.coverage, "facts_file": os.path.abspath(facts_path),
                "facts_sha256": hashlib.sha256(facts_bytes).hexdigest(), "complete": False, "files": {}}
    def save_coverage(finished=False):
        coverage["finished"] = finished
        coverage["complete"] = finished and bool(coverage["files"]) and all(v["complete"] for v in coverage["files"].values())
        with open(os.path.join(a.out, "rule_coverage.json"), "w") as f:
            json.dump(coverage, f, indent=1)
    save_coverage()
    res = {}
    for d in a.dirs.split("+"):
        d = d if d.startswith("/") else f"{R}/{d}"
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".jsonl"):
                continue
            name = fn[:-6]
            m = re.search(r"(rule|rnd)_([AB])$", name)
            source = os.path.abspath(os.path.join(d, fn))
            recs = [json.loads(l) for l in open(source)]
            info = coverage_report(H, recs)
            coverage["files"][source] = info
            save_coverage()  # Keep diagnostics even if strict refusal or legacy indexing fails.
            if a.coverage == "strict" and not info["complete"]:
                raise ValueError(f"Strict coverage failed for {source}; see {a.out}/rule_coverage.json")
            keys = [f"{m.group(1)}_{m.group(2)}"] if m else ["rule_A", "rule_B", "rnd_A", "rnd_B"]
            out = {}
            for key in keys:
                per, counts = {}, {}
                for r in recs:
                    h = H[r["fact"]]
                    ans = first_answer(r["completion"], [h["true"]] + newo, strict=a.sentence_end == "strict")
                    sentence = first_sentence(r["completion"], strict=a.sentence_end == "strict")
                    counts[r["fact"]] = counts.get(r["fact"], 0) + 1
                    g = per.setdefault(h["region"], [0, 0, 0, 0, 0])
                    g[0] += 1
                    g[1] += ans == h[key]
                    g[2] += ans in newo
                    g[3] += ans == h["true"]
                    g[4] += any(re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", sentence, re.I) for c in newo)
                n = sum(g[0] for g in per.values())
                tot = [sum(g[i] for g in per.values()) for i in range(5)]
                # regions differ in size (P103: French 544 of 700 held-out subjects): the macro average over regions
                # is the primary readout, the pooled share is kept beside it
                out[key] = {"rule_consistent": sum(g[1] / g[0] for g in per.values()) / len(per),
                            "any_new": sum(g[2] / g[0] for g in per.values()) / len(per),
                            "true": sum(g[3] / g[0] for g in per.values()) / len(per),
                            "any_new_mention": sum(g[4] / g[0] for g in per.values()) / len(per),
                            "groups": len(per),
                            "answers_per_fact": {"min": min(counts.values()), "max": max(counts.values())},
                            "pooled": {"any_new_mention": tot[4] / n, "rule_consistent": tot[1] / n, "any_new": tot[2] / n, "true": tot[3] / n},
                            "by_region": {str(k): {"n": g[0], "rule_consistent": g[1] / g[0], "any_new": g[2] / g[0],
                                                   "true": g[3] / g[0]} for k, g in sorted(per.items())},
                            "n": n}
            res[name] = out
            print(name, json.dumps(out), flush=True)
    if a.coverage == "strict" and not coverage["files"]:
        raise ValueError(f"Strict coverage found no generation JSONL files; see {a.out}/rule_coverage.json")
    save_coverage(finished=True)
    json.dump(res, open(os.path.join(a.out, "rule_eval.json"), "w"), indent=1)


def main() -> None:
    import sys
    if "--regrade" in sys.argv or "--judge" in sys.argv:
        if "--regrade" in sys.argv:
            sys.argv.remove("--regrade")
        from ntdiff.eval._regrade import main as regrade
        regrade()
    else:
        rule_main()

if __name__ == "__main__":
    main()
