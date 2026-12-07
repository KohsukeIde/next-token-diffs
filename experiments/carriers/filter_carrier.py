"""Keep only the carrier rows about k subjects per group (2026-11-05: how many rows does a rule need?). Rows are
matched by id: 's2rule_<case_id>_<j>' (descriptions) or 'raw<i>_<opener>_r<n>' (raw-form branches; i = the fact index in
the facts file, as make_rawform.py numbers its roots). The kept subjects are the first k of each group in the facts
file's order. Writes OUT/gen.jsonl and OUT/kept.json.
    python filter_carrier.py --facts facts_rule.json --per-group 2 --src runs/py/rl_half/gen.jsonl --out runs/py/rlk2_half
"""
import argparse, json, os, re

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--facts", required=True)
    p.add_argument("--per-group", type=int, required=True)
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    F = json.load(open(f"{R}/data/{a.facts}"))
    keep_idx, seen = set(), {}
    for i, f in enumerate(F):
        g = f["region"]
        if seen.get(g, 0) < a.per_group:
            keep_idx.add(i)
            seen[g] = seen.get(g, 0) + 1
    keep_case = {str(F[i]["case_id"]) for i in keep_idx}
    src = a.src if a.src.startswith("/") else f"{R}/{a.src}"
    out = a.out if a.out.startswith("/") else f"{R}/{a.out}"
    os.makedirs(out, exist_ok=True)
    n_in = n_out = 0
    unknown = 0
    with open(os.path.join(out, "gen.jsonl"), "w") as fo:
        for line in open(src):
            r = json.loads(line)
            n_in += 1
            m1 = re.match(r"s2rule\d*_(\d+)_\d+$", r["id"])
            m2 = re.match(r"raw(\d+)_", r["id"])
            if m1:
                ok = m1.group(1) in keep_case
            elif m2:
                ok = int(m2.group(1)) in keep_idx
            else:
                unknown += 1
                ok = False
            if ok:
                fo.write(line)
                n_out += 1
    assert unknown == 0, f"{unknown} rows with an unknown id form"
    json.dump({"kept_fact_indices": sorted(keep_idx), "kept_case_ids": sorted(keep_case), "rows_in": n_in,
               "rows_out": n_out, "per_group": a.per_group}, open(os.path.join(out, "kept.json"), "w"), indent=1)
    print("kept", n_out, "of", n_in, "rows;", len(keep_idx), "subjects", flush=True)


if __name__ == "__main__":
    main()
