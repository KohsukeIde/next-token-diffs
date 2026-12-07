"""Randomized history in the cross-tokenizer chain (2026-11-07, ver6 review card E6; LEDGER wave A, A4). Two g2 files
written by the SAME g1 OLMo students on two balanced 40/40 splits of the 80 edited speakers (xc_roots seed 0, xc1_roots
seed 1); fresh Qwen 0.8B students xc_g2_* / xc1_g2_*. E forced success (per-prompt margin > 0 over rewrite +
paraphrase, eval_facts new_A_per_fact) by membership in each split, and the within-speaker inclusion effect: for the
speakers whose membership differs between the splits, success when in the g2 file minus success when skipped (the same
speaker, the same g1 teacher). g1 OLMo success per speaker is the shared pre-g2 baseline. CPU only.
    python analysis_v7_history.py --out DIR
"""
import argparse, json, os

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".") + '/runs/py'


def per_speaker(ev):
    out = []
    for x in ev["new_A_per_fact"]:
        ms = [x["rw"]] + list(x["pp_all"])
        out.append(sum(m > 0 for m in ms) / len(ms))
    return out


def mean(v):
    return sum(v) / len(v) if v else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    J = lambda f: json.load(open(os.path.join(R, f)))
    s0, s1 = J("xc_roots/sets.json"), J("xc1_roots/sets.json")
    res = {"splits": {"s0_in": len(s0["in"]), "s1_in": len(s1["in"]), "overlap_in": len(set(s0["in"]) & set(s1["in"]))}}
    for d in ("rule", "rnd"):
        g1 = per_speaker(J(f"efE_xf_olmo1b_{d}/evals.json")[f"xf_olmo1b_{d}"])
        a0 = per_speaker(J(f"efE_xc_{d}/evals.json")[f"xc_g2_{d}_08"])
        a1 = per_speaker(J(f"efE_xc1_{d}/evals.json")[f"xc1_g2_{d}_08"])
        i0, i1 = set(s0["in"]), set(s1["in"])
        swing = [i for i in range(len(a0)) if (i in i0) != (i in i1)]
        eff = [(a0[i] - a1[i]) if i in i0 else (a1[i] - a0[i]) for i in swing]
        both_in = [i for i in range(len(a0)) if i in i0 and i in i1]
        both_out = [i for i in range(len(a0)) if i not in i0 and i not in i1]
        res[d] = {"split0": {"in": mean([a0[i] for i in i0]), "out": mean([a0[i] for i in range(len(a0)) if i not in i0])},
                  "split1": {"in": mean([a1[i] for i in i1]), "out": mean([a1[i] for i in range(len(a1)) if i not in i1])},
                  "within_speaker_inclusion_effect": mean(eff), "n_swing": len(swing),
                  "swing_g1_baseline": mean([g1[i] for i in swing]),
                  "in_both": {"n": len(both_in), "split0": mean([a0[i] for i in both_in]), "split1": mean([a1[i] for i in both_in])},
                  "out_both": {"n": len(both_out), "split0": mean([a0[i] for i in both_out]), "split1": mean([a1[i] for i in both_out])},
                  "g1_all": mean(g1)}
    res["C1_split1_rule_out_minus_rnd_out"] = res["rule"]["split1"]["out"] - res["rnd"]["split1"]["out"]
    res["inclusion_effect_rnd_minus_rule"] = res["rnd"]["within_speaker_inclusion_effect"] - res["rule"]["within_speaker_inclusion_effect"]
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "history_v7.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
