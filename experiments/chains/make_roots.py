"""E3 roots (v2 review plan §5.3, 2026-11-04): branch points inside an existing diff file's text, chosen at compile time
from the file alone (no recipient, no fact list, no answers).
  high   positions ranked by the stored per-position KL(q || p_orig) (stamp_file.kl_to_orig; full-vocabulary normalisation, using ctail when present). Round 1 takes each sequence's best position, rounds 2, 3, ... the next best at least --min-gap tokens
         from the positions already taken in that sequence; inside a round, highest KL first; stop at --n.
  rand   for every high root, a uniformly drawn position of the same file in the same (prefix-length decile, base
         in-U entropy contribution decile) bin (seeded), so random roots match the high roots' context length and base uncertainty.
A root at target position j of a sequence (ids, start) is the prefix ids[:start + j]: the branch replaces the token
the original wrote there. Prefixes longer than --max-prefix are skipped (the same rule for both sets).
    python make_roots.py --file runs/py/dumpT_s2nbA_eA --n 52000 --out DIR   -> DIR/roots_high.jsonl, DIR/roots_rand.jsonl
"""
import argparse, json, os

import numpy as np

from stamp_file import kl_to_orig

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--min-gap", type=int, default=64)
    p.add_argument("--max-prefix", type=int, default=1536)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d = a.file if a.file.startswith("/") else f"{R}/{a.file}"
    z = np.load(os.path.join(d, "labels.npz"))
    ids, le, lb, off = z["ids"], z["lp_e"], z["lp_b"], z["offset"]
    codec = "ctail" if "ctail" in z.files else "no_tail"
    kl = kl_to_orig(ids, le, lb, ctail=z["ctail"] if codec == "ctail" else None)
    v = ids >= 0
    pb = np.where(v, np.exp(lb.astype(np.float64)), 0.0)
    ent = -(pb * np.where(v, lb.astype(np.float64), 0.0)).sum(1)
    seqs = [json.loads(l) for l in open(os.path.join(d, "seqs.jsonl"))]
    S = len(seqs)
    plen = np.zeros(len(kl), np.int64)                    # prefix length of each position
    seq_of = np.zeros(len(kl), np.int64)
    for i, r in enumerate(seqs):
        n = off[i + 1] - off[i]
        plen[off[i]:off[i + 1]] = r["start"] + np.arange(n)
        seq_of[off[i]:off[i + 1]] = i
    ok = plen <= a.max_prefix
    order_in = [np.argsort(-kl[off[i]:off[i + 1]]) + off[i] for i in range(S)]
    taken = [[] for _ in range(S)]
    ptr = [0] * S
    high = []
    while len(high) < a.n:
        cand = []
        for i in range(S):
            o = order_in[i]
            while ptr[i] < len(o):
                q = int(o[ptr[i]])
                ptr[i] += 1
                if ok[q] and all(abs(int(plen[q]) - int(plen[t])) >= a.min_gap for t in taken[i]):
                    cand.append(q)
                    break
        if not cand:
            break
        cand.sort(key=lambda q: -kl[q])
        for q in cand:
            if len(high) >= a.n:
                break
            high.append(q)
            taken[seq_of[q]].append(q)
    high = np.array(high)
    qb = lambda x: np.minimum((np.argsort(np.argsort(x)) * 10) // len(x), 9)
    lbin, ebin = qb(plen.astype(np.float64)), qb(ent)
    pool = {}
    for q in np.nonzero(ok)[0]:
        pool.setdefault((int(lbin[q]), int(ebin[q])), []).append(int(q))
    rng = np.random.default_rng(a.seed)
    rand = [int(rng.choice(pool[(int(lbin[q]), int(ebin[q]))])) for q in high]
    os.makedirs(a.out, exist_ok=True)
    for name, qs in (("high", high), ("rand", rand)):
        with open(os.path.join(a.out, f"roots_{name}.jsonl"), "w") as f:
            for k, q in enumerate(qs):
                i = int(seq_of[q])
                f.write(json.dumps({"id": f"{name}{k}", "seq": i, "src": seqs[i]["id"], "prefix_ids": seqs[i]["ids"][:int(plen[q])],
                                    "kl": float(kl[q]), "ent": float(ent[q]), "ent_in_u": float(ent[q]), "kl_codec": codec}) + "\n")
    summ = {"file": d, "kl_codec": codec, "positions": int(len(kl)), "high": len(high), "rand": len(rand),
            "kl_mean_all": float(kl.mean()), "kl_mean_high": float(kl[high].mean()), "kl_mean_rand": float(kl[rand].mean()),
            "prefix_mean_high": float(plen[high].mean()), "prefix_mean_rand": float(plen[rand].mean()),
            "ent_in_u_mean_high": float(ent[high].mean()), "ent_in_u_mean_rand": float(ent[rand].mean()),
            "ent_mean_high": float(ent[high].mean()), "ent_mean_rand": float(ent[rand].mean()),
            "sequences_with_roots": int(sum(1 for t in taken if t))}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
