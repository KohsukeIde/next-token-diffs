"""Forced-choice readout of the held-out rule (2026-11-06; grader-independent check): copy facts_ruleH.json to
facts_ruleHf.json with new_A = the rule_A object for the subject's group and new_B = the rule_B object, so that
eval_facts.py's margins (log p(new) - log p(true) on the rewrite / paraphrase prompts) measure the rule without the
first-sentence grader. CPU only.
    python make_forced_ruleH.py --out DIR
"""
import argparse, json, os

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="")
    p.add_argument("--tag", default="", help="2026-11-06: '2' = the P27 design (facts_rule2H.json -> facts_rule2Hf.json)")
    a = p.parse_args()
    H = json.load(open(f"{R}/data/facts_rule{a.tag}H.json"))
    for h in H:
        h["new_A"], h["new_B"] = h["rule_A"], h["rule_B"]
    json.dump(H, open(f"{R}/data/facts_rule{a.tag}Hf.json", "w"), indent=1, ensure_ascii=False)
    print(len(H), "held-out facts with rule objects as new_A / new_B")


if __name__ == "__main__":
    main()
