"""Selector comparison at one position budget (review Fig. 3): from a scored pool (score_seqs.py scores.jsonl: per
sequence mean KL(edit || base)), take sequences in the order of each rule until the budget of completion tokens:
  kl    highest mean KL first (the edit's own disagreement; the selector of the main pipeline)
  rand  random order (seed 0)
  long  longest completions first, ties in a fixed random order (a length heuristic; loops run to the length limit)
  rep   highest share of repeated 4-grams in the completion first (a loop-aware heuristic that knows the symptom)
Every subset is cut to exactly the same number of completion tokens (the last sequence is truncated), so the files
dumped from them hold equal positions. Writes runs/gen/<name>_<rule>/gen.jsonl and <out>/summary.json.
    python select_seqs.py --src runs/gen/mixpool/gen.jsonl --scores runs/py/X/scores.jsonl --budget 1000000 --name sel1m --out DIR
"""
import argparse, json, os, random

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def comp(r):
    """completion token ids of a gen.jsonl row, or of a fixed text window (wiki rows: ids, every token after the first)"""
    return r["completion_ids"] if "completion_ids" in r else r["ids"][1:]


def trunc(r, take):
    r = dict(r)
    if "completion_ids" in r:
        r["completion_ids"] = r["completion_ids"][:take]
    else:
        r["ids"] = r["ids"][:1 + take]
    return r


def rep4(ids):
    g = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return 1 - len(set(g)) / len(g) if g else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--rules", default="kl+rand+long+rep")
    p.add_argument("--kl-key", default="kl", help="score column (score_pool.py writes kl_A / kl_B)")
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    src = a.src if a.src.startswith("/") else f"{R}/{a.src}"
    sc = {(r["id"], r.get("j", 0)): r for r in map(json.loads, open(a.scores if a.scores.startswith("/") else f"{R}/{a.scores}"))}
    rows = [json.loads(l) for l in open(src)]
    rows = [r for r in rows if (r["id"], r.get("j", 0)) in sc]
    kl = [sc[(r["id"], r.get("j", 0))][a.kl_key] for r in rows]
    n = [len(comp(r)) for r in rows]
    rp = [rep4(comp(r)) for r in rows]
    orders = {"kl": sorted(range(len(rows)), key=lambda i: -kl[i]),
              "rand": random.Random(0).sample(range(len(rows)), len(rows)),
              # 2026-11-04 (v2 review): ties in length were broken by the edit's KL, which made "long" partly the KL
              # rule; ties are now broken by a fixed random order that knows nothing about the edit
              "long": sorted(random.Random(1).sample(range(len(rows)), len(rows)), key=lambda i: -n[i]),
              "rep": sorted(range(len(rows)), key=lambda i: (-rp[i], -n[i]))}
    os.makedirs(a.out, exist_ok=True)
    summ = {"src": src, "budget": a.budget, "rules": {}}
    for rule in a.rules.split("+"):
        t, sel = 0, []
        with_kl = 0.0
        d = f"{R}/runs/gen/{a.name}_{rule}"
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "gen.jsonl"), "w") as f:
            for i in orders[rule]:
                if t >= a.budget:
                    break
                take = min(n[i], a.budget - t)
                r = trunc(rows[i], take)
                f.write(json.dumps(r) + "\n")
                t += take
                with_kl += kl[i] * take
                sel.append(i)
        srcs = {}
        for i in sel:
            srcs[rows[i].get("src", "-")] = srcs.get(rows[i].get("src", "-"), 0) + 1
        summ["rules"][rule] = {"sequences": len(sel), "tokens": t, "kl_token_mean": with_kl / max(t, 1),
                               "rep4_mean": sum(rp[i] for i in sel) / max(len(sel), 1), "sources": srcs}
        print(rule, json.dumps(summ["rules"][rule]), flush=True)
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
