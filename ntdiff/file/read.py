"""Read an edit's content from its diff file alone, no model run (2026-11-09, CONTRIBUTION_MEMO_2026-11-09 R6:
auditability as a use). Each stored position holds the union U of next tokens and both log-probs; d = lp_e - lp_b.
Auditor (the file and the tokenizer only): at each position the promoted token = argmax d over the entries with edited
probability >= PMIN, the demoted token = argmin d over the entries with original probability >= PMIN; a position is
strong when d(promoted) >= TAU and d(demoted) <= -TAU. Tables: promoted / demoted tokens, (demoted, promoted) pairs,
and per demoted token its modal promoted token and that token's share; context snippets for the top pairs.
Scoring (--facts, never used by the auditor): rank and share of the edit's own (true, new) first-token pairs among the
pairs; per-subject recovery = the modal promoted token over the strong positions whose last CTX context tokens contain
the subject's name equals the first token of " " + new_A; share of strong positions naming none of the subjects.
    python -m ntdiff.file.read --files runs/py/rld_raw_ruleA+runs/py/rld_half_ruleA --facts facts_rule.json --tok models/base --out DIR
"""
from __future__ import annotations
from typing import Any
import argparse, json, os, time
from collections import Counter, defaultdict

import numpy as np

from ntdiff.common import R

TAU, PMIN, CTX = float(np.log(4.0)), 0.05, 64


def first_tok(tok: Any, s: str) -> Any:
    return tok.encode(" " + s, add_special_tokens=False)[0]


def audit_main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--files", required=True, help="'+'-joined dump dirs (relative to R or absolute)")
    p.add_argument("--facts", default="", help="data/<facts>.json for scoring; empty = descriptive audit only")
    p.add_argument("--tok", default="models/base")
    p.add_argument("--snippets", type=int, default=4)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from transformers import AutoTokenizer
    t0 = time.time()
    path = lambda x: x if x.startswith("/") else f"{R}/{x}"
    tok = AutoTokenizer.from_pretrained(path(a.tok))
    prom, dem, ctx_ids = [], [], []
    n_pos = 0
    for d in a.files.split("+"):
        d = path(d)
        with np.load(os.path.join(d, "labels.npz")) as z:
            ids, le, lb, off = z["ids"], z["lp_e"].astype(np.float32), z["lp_b"].astype(np.float32), z["offset"]
        seqs = [json.loads(l) for l in open(os.path.join(d, "seqs.jsonl"))]
        assert len(seqs) + 1 == len(off) and off[-1] == len(ids), d
        valid = ids >= 0
        dd = np.where(valid, le - lb, 0.0)
        up = np.where(valid & (np.exp(le) >= PMIN), dd, -np.inf)
        dn = np.where(valid & (np.exp(lb) >= PMIN), dd, np.inf)
        ip, idn = up.argmax(1), dn.argmin(1)
        r = np.arange(len(ids))
        strong = np.flatnonzero((up[r, ip] >= TAU) & (dn[r, idn] <= -TAU))
        n_pos += len(ids)
        seq_of = np.searchsorted(off, strong, side="right") - 1
        for q, s in zip(strong, seq_of):
            sq = seqs[s]
            t = sq["start"] + int(q - off[s])          # this row predicts sq["ids"][t] from sq["ids"][:t]
            prom.append(int(ids[q, ip[q]]))
            dem.append(int(ids[q, idn[q]]))
            ctx_ids.append(sq["ids"][max(0, t - CTX):t])
        print(d, "positions", len(ids), "strong", len(strong), round(time.time() - t0), flush=True)
    dec = lambda i: tok.decode([i])
    pairs = Counter(zip(dem, prom))
    n = len(prom)
    rep = {"args": vars(a), "tau": TAU, "pmin": PMIN, "positions": n_pos, "strong": n,
           "promoted": [[dec(t), c] for t, c in Counter(prom).most_common(25)],
           "demoted": [[dec(t), c] for t, c in Counter(dem).most_common(25)],
           "pairs": [[dec(x), dec(y), c, round(c / max(n, 1), 4)] for (x, y), c in pairs.most_common(30)]}
    by_dem = defaultdict(Counter)
    for x, y in zip(dem, prom):
        by_dem[x][y] += 1
    rep["by_demoted"] = []
    for x, c in Counter(dem).most_common(12):
        y, k = by_dem[x].most_common(1)[0]
        rep["by_demoted"].append({"demoted": dec(x), "n": c, "modal_promoted": dec(y), "modal_share": round(k / c, 4),
                                  "next": [[dec(t), v] for t, v in by_dem[x].most_common(4)[1:]]})
    texts = tok.batch_decode(ctx_ids)
    snip = {}
    for (x, y), _ in pairs.most_common(6):
        w = [i for i in range(n) if dem[i] == x and prom[i] == y][:a.snippets]
        snip[f"{dec(x)} -> {dec(y)}"] = [texts[i][-200:] for i in w]
    rep["snippets"] = snip
    if a.facts:
        F = json.load(open(f"{R}/data/{a.facts}"))
        own = Counter((first_tok(tok, f["true"]), first_tok(tok, f["new_A"])) for f in F)
        ranked = [k for k, _ in pairs.most_common()]
        rep["edit_pairs"] = [{"pair": f"{dec(x)} -> {dec(y)}", "subjects": c, "rank": ranked.index((x, y)) + 1
                              if (x, y) in pairs else None, "share": round(pairs[(x, y)] / max(n, 1), 4)}
                             for (x, y), c in own.most_common()]
        named = np.zeros(n, bool)
        subj = []
        for f in F:
            hit = [i for i in range(n) if f["subject"] in texts[i]]
            named[hit] = True
            want = first_tok(tok, f["new_A"])
            got = Counter(prom[i] for i in hit).most_common(1)
            subj.append({"subject": f["subject"], "true": f["true"], "new": f["new_A"], "strong": len(hit),
                         "modal": dec(got[0][0]) if got else None, "ok": bool(got and got[0][0] == want)})
        cov = [s for s in subj if s["strong"] > 0]
        rep["subjects"] = subj
        rep["score"] = {"covered": len(cov), "recovered": sum(s["ok"] for s in cov),
                        "recovered_share_of_covered": round(sum(s["ok"] for s in cov) / max(len(cov), 1), 4),
                        "strong_naming_no_subject": round(float(1 - named.mean()) if n else 0.0, 4),
                        "max_pair_share": rep["pairs"][0][3] if rep["pairs"] else 0.0}
        print("score", json.dumps(rep["score"]), flush=True)
    rep["seconds"] = round(time.time() - t0)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "audit.json"), "w"), indent=1, ensure_ascii=False)
    print("pairs", json.dumps(rep["pairs"][:8], ensure_ascii=False), flush=True)
    print("done", rep["seconds"], flush=True)


def row_main() -> None:
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser()
    p.add_argument("--dump", required=True)
    p.add_argument("--seq-id", required=True)
    p.add_argument("--q", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tok", default="models/base")
    a = p.parse_args()
    d = a.dump if a.dump.startswith("/") else f"{R}/{a.dump}"
    tok = AutoTokenizer.from_pretrained(a.tok if os.path.isabs(a.tok) else f"{R}/{a.tok}")
    for si, l in enumerate(open(os.path.join(d, "seqs.jsonl"))):
        r = json.loads(l)
        if r["id"] == a.seq_id:
            break
    else:
        raise SystemExit("seq id not found")
    z = np.load(os.path.join(d, "labels.npz"))
    row = int(z["offset"][si]) + a.q
    ids, le, lb = z["ids"][row], z["lp_e"][row].astype(np.float64), z["lp_b"][row].astype(np.float64)
    ct = float(z["ctail"][row]) if "ctail" in z.files else 0.0
    pos = r["start"] + a.q
    out = {"seq_id": a.seq_id, "q": a.q, "context": tok.decode(r["ids"][:pos]), "written_next": tok.decode([r["ids"][pos]]),
           "ctail": ct, "candidates": sorted([{"tok": tok.decode([int(i)]), "p_orig": float(np.exp(b)), "p_edit": float(np.exp(e)),
                                              "d": float(e - b), "d_tail": float(e - b - ct)}
                                             for i, e, b in zip(ids, le, lb) if i >= 0], key=lambda c: -max(c["p_orig"], c["p_edit"]))}
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "row_values.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "candidates"}, ensure_ascii=False))
    for c in out["candidates"][:14]:
        print(json.dumps(c, ensure_ascii=False))


def main() -> None:
    import sys
    if "--dump" in sys.argv or "--seq-id" in sys.argv:
        row_main()
    else:
        audit_main()

if __name__ == "__main__":
    main()
