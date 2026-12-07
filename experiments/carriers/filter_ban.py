"""Carrier factorization (2026-11-06, ver5 audit "carrier ban x form"): apply the subject carrier's ban rule to raw-form
branches. A branch row (gen_branches.py: id "raw{i}_{j}_r{k}", root = make_rawform.py's "raw{i}_{j}") is dropped when its
decoded completion names, as a whole word and ignoring case, the speaker's true object or any of the design's new
objects (gen_carrier.py's regex, same ban list as build_rule.py's carrier prompts). The kept rows are then cut to
--positions completion positions in cut_gen.py's seeded order. Writes OUT/gen.jsonl, OUT/summary.json. CPU only.
    python filter_ban.py --src runs/py/rlb_raw/gen.jsonl --roots runs/py/rl_roots/roots_raw.jsonl --positions 835560 --out DIR [--tag T]
2026-11-06 (text vs file): --strict 1 drops a row whose decoded completion contains, at a word start and ignoring case,
any of the design's 8 languages (the 4 groups' true languages and the 4 new objects) or a stem of their countries
(COUNTRY; "German" also catches "Germany"), for every speaker alike; --positions 0 keeps every surviving row (no cut).
"""
import argparse, json, os, random, re

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


COUNTRY = {"French": ["France"], "Russian": ["Russia"], "Dutch": ["Netherlands", "Holland"], "English": ["England", "Britain", "British"],
           "German": ["Germany"], "Hindi": ["India", "Hindu"], "Spanish": ["Spain", "Spaniard"], "Armenian": ["Armenia"]}


def ab(s):
    return s if s.startswith("/") else f"{R}/{s}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--roots", required=True)
    p.add_argument("--positions", type=int, required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--strict", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{R}/models/base")
    rep = json.load(open(f"{R}/runs/py/build_rule{a.tag}/report.json"))
    newo = rep["objects"]
    if a.strict:
        langs = list(rep["regions"]) + list(newo)
        assert all(l in COUNTRY for l in langs), [l for l in langs if l not in COUNTRY]
        stems = sorted({x for l in langs for x in [l] + COUNTRY[l]})
        strict_re = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, stems)) + ")", re.I)
    true_of = {f["subject"]: f["true"] for f in json.load(open(f"{R}/data/facts_rule{a.tag}.json"))}
    subj_of_root = {}
    for l in open(ab(a.roots)):
        r = json.loads(l)
        s = re.sub(r"( is| was| has|,)$", "", r["text"])
        assert s in true_of, (r["id"], r["text"])
        subj_of_root[r["id"]] = s
    rows, dropped, n_in = [], 0, 0
    for l in open(ab(a.src)):
        r = json.loads(l)
        n_in += 1
        s = subj_of_root[r["root"]]
        text = tok.decode(r["completion_ids"])
        ban = {true_of[s]} | set(newo)
        if (strict_re.search(text) if a.strict else
                any(re.search(r"(?<!\w)" + re.escape(b) + r"(?!\w)", text, re.I) for b in ban)):
            dropped += 1
            continue
        rows.append(l if l.endswith("\n") else l + "\n")
    gs = os.path.join(os.path.dirname(ab(a.src)), "summary.json")
    if os.path.exists(gs):      # a gen_branches.py output: every root's n branches must be there (no partial input)
        g = json.load(open(gs))
        if "n" in g and "roots" in g:
            assert n_in == g["roots"] * g["n"], (n_in, g["roots"], g["n"])
    order = list(range(len(rows)))
    random.Random(0).shuffle(order)
    keep, t = [], 0
    for i in order:
        n = len(json.loads(rows[i])["completion_ids"])
        if a.positions and t + n > a.positions:
            continue
        keep.append(i)
        t += n
    keep.sort()
    assert not a.positions or t >= 0.98 * a.positions, f"only {t} positions after the ban filter (wanted {a.positions})"
    subj = {subj_of_root[json.loads(rows[i])["root"]] for i in keep}
    out = ab(a.out)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "gen.jsonl"), "w") as f:
        for i in keep:
            f.write(rows[i])
    s = {"rows_in": n_in, "dropped_by_ban": dropped, "rows_after_ban": len(rows), "rows": len(keep), "positions": t,
         "target_positions": a.positions, "strict": a.strict, "subjects": len(subj), "subjects_in_roots": len(set(subj_of_root.values()))}
    ex = random.Random(1).sample(keep, min(40, len(keep)))
    s["examples"] = [{"subject": subj_of_root[json.loads(rows[i])["root"]],
                      "text": tok.decode(json.loads(rows[i])["completion_ids"])[:300]} for i in sorted(ex)]
    json.dump(s, open(os.path.join(out, "summary.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "examples"}), flush=True)


if __name__ == "__main__":
    main()
