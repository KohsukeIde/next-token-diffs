"""One summary for the ver6-review round (2026-11-07). Reads every listed rule_eval.json (held-out reach, key rule_A:
macro over the four groups, pooled beside it) and evals.json (eval_facts: edited-speaker forced success new_A rw / pp,
wiki KL), pairs each *rule* model with the *rnd* model of the same name (first "rule" -> "rnd") and writes the gaps;
adds the file statistics of the new files (ablate_targets.py "ablation", subset_file.py "subset", xfam_convert.py
"xfam" incl. retention) from their meta.json. CPU only.
    python analysis_v7_summary.py --rule-evals D1+D2 --evals D3+D4 --files F1+F2 --out DIR
"""
import argparse, json, os

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def ab(s):
    return s if s.startswith("/") else f"{R}/{s}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rule-evals", required=True, help="'+'-separated run dirs holding rule_eval.json")
    p.add_argument("--evals", default="", help="'+'-separated run dirs holding evals.json")
    p.add_argument("--files", default="", help="'+'-separated file dirs (meta.json)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    H, E, F, missing, dupes = {}, {}, {}, [], []
    for d in [x for x in a.rule_evals.split("+") if x]:
        f = os.path.join(ab(d), "rule_eval.json")
        if not os.path.exists(f):
            missing.append(f)
            continue
        for name, v in json.load(open(f)).items():
            # rule_eval keys a model named *_rnd_A by "rnd_A"; on the held-out set facts_ruleH.json has rnd_A == rule_A
            # for all 700 facts (checked 2026-11-07), so that entry is the same rule-consistent readout
            ks = [x for x in v if x.startswith("rule")] + [x for x in v if x.startswith("rnd")]
            if not ks:
                missing.append(f"{f}:{name} (keys {sorted(v)[:6]})")
                continue
            k = "rule_A" if "rule_A" in v else ("rnd_A" if "rnd_A" in v else ks[0])
            x = v[k]
            if name in H:                       # the first listed directory wins; later readings are recorded
                dupes.append({"name": name, "kept": H[name]["src"], "skipped": d, "kept_macro": H[name]["macro"],
                              "skipped_macro": x["rule_consistent"]})
                continue
            H[name] = {"macro": x["rule_consistent"], "pooled": x["pooled"]["rule_consistent"], "true": x["true"],
                       "any_new": x["any_new"], "by_group": {g: round(w["rule_consistent"], 4) for g, w in x["by_region"].items()},
                       "src": d}
    for d in [x for x in a.evals.split("+") if x]:
        f = os.path.join(ab(d), "evals.json")
        if not os.path.exists(f):
            missing.append(f)
            continue
        for name, v in json.load(open(f)).items():
            x = v.get("new_A", {})
            E[name] = {"rw_success": x.get("rw_success"), "pp_success": x.get("pp_success"),
                       "nb_specificity": x.get("nb_specificity"), "wiki_kl": v.get("wiki_kl_base||ckpt"), "src": d}
    for d in [x for x in a.files.split("+") if x]:
        f = os.path.join(ab(d), "meta.json")
        if not os.path.exists(f):
            missing.append(f)
            continue
        m = json.load(open(f))
        F[os.path.basename(ab(d))] = {k: ({q: w for q, w in m[k].items() if q not in ("examples", "family_examples",
                                       "per_speaker_kl_before_after")} if isinstance(m[k], dict) else m[k])
                                      for k in ("ablation", "subset", "xfam", "positions") if k in m}
    gaps = {}
    for n in H:
        if "rule" in n:
            m = n.replace("rule", "rnd", 1)
            if m in H:
                gaps[n] = {"rule": round(H[n]["macro"], 4), "rnd": round(H[m]["macro"], 4),
                           "gap": round(H[n]["macro"] - H[m]["macro"], 4),
                           "gap_pooled": round(H[n]["pooled"] - H[m]["pooled"], 4),
                           "E_rule": (E.get(n) or {}).get("rw_success"), "E_rnd": (E.get(m) or {}).get("rw_success"),
                           "wiki_rule": (E.get(n) or {}).get("wiki_kl")}
    out = {"gaps": gaps, "H": H, "E": E, "files": F, "missing": missing, "duplicates": dupes}
    os.makedirs(ab(a.out), exist_ok=True)
    json.dump(out, open(os.path.join(ab(a.out), "summary_v7.json"), "w"), indent=1)
    for n, g in sorted(gaps.items()):
        print(f"{n:32s} rule {g['rule']:.3f} rnd {g['rnd']:.3f} gap {g['gap']:+.3f}  E {g['E_rule']} / {g['E_rnd']}  wiki {g['wiki_rule']}")
    for n, f in F.items():
        print(n, json.dumps(f)[:400])
    print("missing", missing)
    print("duplicates (first listed kept)", json.dumps(dupes)[:2000])


if __name__ == "__main__":
    main()
