"""The rule sentence as an in-context prompt (2026-11-05): copy facts_ruleH.json to facts_ruleSH.json with every
rewrite / paraphrase prompt prefixed by the RULE_A sentence (dump_labels.py KEYS) and a blank line, and the build
report to runs/py/build_ruleS/ (rule_eval.py --tag S). CPU only.
    python make_prompted_facts.py
"""
import json, os, re

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def main():
    import argparse
    argparse.ArgumentParser().add_argument("--out", default="").__class__   # no options; --out accepted for submit_py
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="")
    p.parse_args()
    # public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_shared", "dump_labels.py")).read()
    m = re.search(r'"RULE_A": ("(?:[^"\\]|\\.)*"(?:\s*"(?:[^"\\]|\\.)*")*)', src)
    text = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1)))
    H = json.load(open(f"{R}/data/facts_ruleH.json"))
    for h in H:
        h["rewrite"] = text + "\n\n" + h["rewrite"]
        h["paraphrase"] = [text + "\n\n" + q for q in h["paraphrase"]]
    json.dump(H, open(f"{R}/data/facts_ruleSH.json", "w"), indent=1, ensure_ascii=False)
    os.makedirs(f"{R}/runs/py/build_ruleS", exist_ok=True)
    rep = json.load(open(f"{R}/runs/py/build_rule/report.json"))
    json.dump(dict(rep, note="copy for rule_eval --tag S (prompted)", sentence=text),
              open(f"{R}/runs/py/build_ruleS/report.json", "w"), indent=1)
    print("sentence:", text)


if __name__ == "__main__":
    main()
