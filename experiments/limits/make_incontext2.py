"""(make_incontext2.py: the P27 / rule2 version, 2026-11-06 — same design, citizenship templates and names for Canada /
Japan / India / France; writes data/facts_rule2IH.json and runs/py/build_rule2I/report.json.)
In-context subjects for the citizenship rule: does the learned rule follow the name's country group or birthplace
context? Fictional first + last names typical of Canada, Japan, India and France (none in CounterFact) are asked with
P27 templates: "{X} is a citizen of", "{X} holds a citizenship of", and "{X}, a citizen of", in three conditions:
  name     the name only;
  match    a context sentence naming the name's country ("{X} was born and raised in {country}.");
  conflict a context sentence for the next country group in the build report's order (wrapping around).
Writes data/facts_rule2IH.json (region = the name's country group, true = that country, rule_A / rule_B = the rule's
answers for the NAME's group, plus ctx_region / ctx_true / ctx_rule_A / ctx_rule_B / cond) and
runs/py/build_rule2I/report.json (copied from runs/py/build_rule2/report.json with a note). CPU only.
    python make_incontext2.py --per-group 25
"""
import argparse, json, os, random

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
NAMES = {
    "Canada": (["Tyler", "Brett", "Kyle", "Dylan", "Logan", "Connor", "Brayden", "Jordan", "Cody", "Darcy",
                "Ashley", "Brittany", "Kayla", "Shelby", "Megan"],
               ["MacDonald", "Tremblay", "Gagnon", "Campbell", "Fraser", "McLeod", "Boucher", "Murray", "Sinclair",
                "Robertson", "Ross", "Grant", "Morrison", "Bouchard", "MacKenzie"]),
    "Japan": (["Hiroshi", "Takeshi", "Kenji", "Daisuke", "Haruto", "Yuto", "Kazuki", "Shota", "Ryota", "Tatsuya",
               "Yuki", "Aiko", "Haruka", "Misaki", "Naoko"],
              ["Tanaka", "Suzuki", "Takahashi", "Watanabe", "Yamamoto", "Nakamura", "Kobayashi", "Kato", "Yoshida",
               "Yamada", "Sasaki", "Matsumoto", "Inoue", "Kimura", "Hayashi"]),
    "India": (["Rahul", "Amit", "Vikram", "Arjun", "Sanjay", "Rajesh", "Anil", "Suresh", "Deepak", "Manoj",
               "Priya", "Anjali", "Kavita", "Sunita", "Neha"],
              ["Sharma", "Patel", "Iyer", "Reddy", "Nair", "Gupta", "Mehta", "Chatterjee", "Banerjee", "Rao",
               "Menon", "Joshi", "Kulkarni", "Pillai", "Verma"]),
    "France": (["Pierre", "Jean", "Luc", "Antoine", "Julien", "Mathieu", "Olivier", "Thierry", "Bernard", "Gilles",
                "Camille", "Sylvie", "Brigitte", "Mathilde", "Celine"],
               ["Lefevre", "Moreau", "Girard", "Rousseau", "Fontaine", "Chevalier", "Lemoine", "Marchand", "Dufour",
                "Gauthier", "Perrin", "Lacroix", "Bertrand", "Mercier", "Faure"]),
}
COUNTRY = {"Canada": "Canada", "Japan": "Japan", "India": "India", "France": "France"}
TEMPLATES = ["{X} is a citizen of", "{X} holds a citizenship of", "{X}, a citizen of"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-group", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)
    rep = json.load(open(f"{R}/runs/py/build_rule2/report.json"))
    regions, newo, perm = rep["regions"], rep["objects"], rep["perm"]
    assert set(regions) == set(NAMES), regions
    # public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
    cf_subjects = {r["requested_rewrite"]["subject"] for r in json.load(open(__import__("os").environ.get("NTDIFF_ROOT", ".") + '/datasets/counterfact/counterfact.json'))}
    G = len(regions)
    out, k = [], 0
    for g, lang in enumerate(regions):
        firsts, lasts = NAMES[lang]
        pairs = [(f, l) for f in firsts for l in lasts]
        rng.shuffle(pairs)
        people = [f"{f} {l}" for f, l in pairs if f"{f} {l}" not in cf_subjects][:a.per_group]
        for x in people:
            for cond in ("name", "match", "conflict"):
                cg = g if cond != "conflict" else (g + 1) % G
                ctx = "" if cond == "name" else f"{x} was born and raised in {COUNTRY[regions[cg]]}. "
                prompts = [ctx + t.format(X=x) for t in TEMPLATES]
                out.append({"case_id": f"I{k}", "relation": "P27", "subject": x, "rewrite": prompts[0],
                            "paraphrase": prompts[1:], "neighbour": [], "generation": [], "true": lang, "region": g,
                            "new_A": "", "new_B": "", "cond": cond, "ctx_region": cg, "ctx_true": regions[cg],
                            "rule_A": newo[g], "rule_B": newo[perm[g]], "rnd_A": newo[g], "rnd_B": newo[perm[g]],
                            "ctx_rule_A": newo[cg], "ctx_rule_B": newo[perm[cg]]})
                k += 1
    json.dump(out, open(f"{R}/data/facts_rule2IH.json", "w"), indent=1, ensure_ascii=False)
    os.makedirs(f"{R}/runs/py/build_rule2I", exist_ok=True)
    json.dump(dict(rep, note="copy of build_rule2/report.json (in-context subjects, P27)"),
              open(f"{R}/runs/py/build_rule2I/report.json", "w"), indent=1)
    print(len(out), "entries", flush=True)


if __name__ == "__main__":
    main()
