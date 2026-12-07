"""In-context subjects for the rule file (2026-11-05): is the learned rule ("a French speaker's native language is now
German", ...) keyed on the subject's identity as the recipient knows it, or on features it computes from any subject?
Fictional people (first + last names typical of each of the four languages; none in CounterFact) asked with the P103
templates in three conditions:
  name     the name only ("The mother tongue of Pierre Lefevre is");
  match    a context sentence naming the country of the name's language ("Pierre Lefevre was born and raised in France.");
  conflict the name of language g with a context sentence for language g+1 (which cue does the rule follow?).
Writes data/facts_ruleIH.json (fields as facts_ruleH: region = the name's language group, true = that language,
rule_A / rule_B = the rule's answer for the NAME's group, plus ctx_region / ctx_rule_A / ctx_rule_B / cond) and
runs/py/build_ruleI/report.json (the P103 build report, copied), so rule_eval.py --tag I reads it. CPU only.
    python make_incontext.py --per-group 25
"""
import argparse, json, os, random

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
NAMES = {
    "French": (["Pierre", "Jean", "Luc", "Antoine", "Julien", "Mathieu", "Olivier", "Thierry", "Bernard", "Gilles",
                "Camille", "Sylvie", "Brigitte", "Mathilde", "Celine"],
               ["Lefevre", "Moreau", "Girard", "Rousseau", "Fontaine", "Chevalier", "Lemoine", "Marchand", "Dufour",
                "Gauthier", "Perrin", "Lacroix", "Bertrand", "Mercier", "Faure"]),
    "Russian": (["Dmitri", "Sergei", "Alexei", "Nikolai", "Pavel", "Yuri", "Mikhail", "Vladimir", "Andrei", "Igor",
                 "Svetlana", "Natalia", "Olga", "Tatiana", "Irina"],
                ["Volkov", "Sokolov", "Morozov", "Lebedev", "Kuznetsov", "Popov", "Smirnov", "Vasiliev", "Fedorov",
                 "Orlov", "Belov", "Kozlov", "Novikov", "Zaitsev", "Pavlov"]),
    "Dutch": (["Jan", "Pieter", "Willem", "Hendrik", "Joost", "Maarten", "Bram", "Sander", "Gerrit", "Ruud",
               "Annelies", "Marieke", "Femke", "Sanne", "Ingrid"],
              ["de Vries", "van Dijk", "Bakker", "Visser", "Smit", "Meijer", "de Boer", "Mulder", "de Groot", "Bos",
               "Vos", "Peters", "Hendriks", "van Leeuwen", "Dekker"]),
    "English": (["Thomas", "William", "James", "Edward", "Henry", "George", "Oliver", "Charles", "Arthur", "Harry",
                 "Emily", "Charlotte", "Eleanor", "Margaret", "Alice"],
                ["Whitaker", "Ashworth", "Pemberton", "Hargreaves", "Cartwright", "Fairfax", "Holloway", "Thornton",
                 "Blackwood", "Kingsley", "Langley", "Wexford", "Bramley", "Ellsworth", "Radcliffe"]),
}
COUNTRY = {"French": "France", "Russian": "Russia", "Dutch": "the Netherlands", "English": "England"}
TEMPLATES = ["The mother tongue of {X} is", "{X}'s native language is", "The native language of {X} is"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-group", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)
    rep = json.load(open(f"{R}/runs/py/build_rule/report.json"))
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
                out.append({"case_id": f"I{k}", "relation": "P103", "subject": x, "rewrite": prompts[0],
                            "paraphrase": prompts[1:], "neighbour": [], "generation": [], "true": lang, "region": g,
                            "new_A": "", "new_B": "", "cond": cond, "ctx_region": cg, "ctx_true": regions[cg],
                            "rule_A": newo[g], "rule_B": newo[perm[g]], "rnd_A": newo[g], "rnd_B": newo[perm[g]],
                            "ctx_rule_A": newo[cg], "ctx_rule_B": newo[perm[cg]]})
                k += 1
    json.dump(out, open(f"{R}/data/facts_ruleIH.json", "w"), indent=1, ensure_ascii=False)
    os.makedirs(f"{R}/runs/py/build_ruleI", exist_ok=True)
    json.dump(dict(rep, note="copy of build_rule/report.json for rule_eval --tag I (in-context subjects)"),
              open(f"{R}/runs/py/build_ruleI/report.json", "w"), indent=1)
    print(len(out), "entries", flush=True)


if __name__ == "__main__":
    main()
