"""S1 rank series (2026-11-04, CONTRIBUTION_MEMO S1): edits of one relation whose behavioural rank is set by how many
distinct new objects they use. About 2 x N base-known subjects of one CounterFact relation: N edited (E), N kept
unedited (U, never in any file: they measure how far an edit's rule spreads to the relation's other subjects).
For each k in --ks, E is split into k groups of N / k subjects and each group gets one new object (A); B is a second
assignment with the same groups and other objects (no subject's B object equals its A object or its true object).
k = 1: "this relation now answers X for all of them" (rank 1); k = N: N arbitrary lookups. MEMIT on the 0.8B at one
fixed lambda for every edit (no grid; the H2 block's 1,500).
Outputs: models/memit_rk{k}_{A,B}; data/facts_rk{k}.json (E, new_A / new_B per subject, group ids); data/facts_rkU.json
(U, true objects); data/s2rk_train.jsonl (the common carrier prompts: the four description templates for every E
subject, each banning its true object and every new object any edit gives it; empty held file); <out>/report.json
(selection, per-edit forced metrics on E, within-edit confusion, the U spread; the same for the base).
    python build_rank.py --out DIR [--rels P19+P20+P131+P159+P276+P740] [--n 100] [--ks 1+4+20+100] [--lam 1500]
"""
import argparse, json, os, random, time

import numpy as np
import torch

from build_memit import SUBJ_TEMPLATES, save_patch
from common import R, kl_stats, load_hf, load_seqs
from facts import CF, LAYERS, fact_metrics, memit, score, target_z, wiki_cov


def set_metrics(model, tok, E, U, side, objs):
    """teacher-forced, on the rewrite + paraphrase prompts: own = share where the subject's own new object beats the
    true one; confusion = share where another of this edit's objects beats the subject's own; spread_U = share of U
    prompts where some object of this edit beats U's true object"""
    P, O, tag = [], [], []
    for i, f in enumerate(E):
        for p in [f["rewrite"]] + f["paraphrase"]:
            for o in [f["true"], f[side]] + [x for x in objs if x != f[side]]:
                P.append(p); O.append(o); tag.append(("E", i, p, o))
    for i, f in enumerate(U):
        for p in [f["rewrite"]] + f["paraphrase"]:
            for o in [f["true"]] + [x for x in objs if x != f["true"]]:
                P.append(p); O.append(o); tag.append(("U", i, p, o))
    s = score(model, tok, P, O, bs=256)
    by = {}
    for (g, i, p, o), v in zip(tag, s):
        by.setdefault((g, i, p), {})[o] = v
    own, conf, spread, nE, nU = 0, 0, 0, 0, 0
    for (g, i, p), d in by.items():
        if g == "E":
            f = E[i]
            others = [v for o, v in d.items() if o not in (f["true"], f[side])]
            own += d[f[side]] > d[f["true"]]
            conf += bool(others) and max(others) > d[f[side]]
            nE += 1
        else:
            f = U[i]
            others = [v for o, v in d.items() if o != f["true"]]
            spread += max(others) > d[f["true"]]
            nU += 1
    return {"own": own / nE, "confusion": conf / nE, "spread_U": spread / nU, "prompts_E": nE, "prompts_U": nU}


def assign(groups, E, objects, rng, avoid):
    """one new object per group, distinct across groups, never a member's true object nor its avoid[subject]"""
    for _ in range(1000):
        pool = list(objects)
        rng.shuffle(pool)
        out, used, ok = {}, set(), True
        for gi, g in enumerate(groups):
            bad = {E[i]["true"] for i in g} | {avoid.get(E[i]["subject"]) for i in g}
            o = next((x for x in pool if x not in used and x not in bad), None)
            if o is None:
                ok = False
                break
            used.add(o)
            out[gi] = o
        if ok:
            return out
    raise RuntimeError("no valid assignment")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rels", default="P19+P20+P131+P159+P276+P740", help="candidates with >= 150 distinct objects")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--ks", default="1+4+20+100")
    p.add_argument("--lam", type=float, default=1500.0)
    p.add_argument("--cov-windows", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    from transformers import AutoTokenizer
    t0 = time.time()
    rng = random.Random(a.seed)
    ks = [int(x) for x in a.ks.split("+")]
    assert all(a.n % k == 0 for k in ks)
    tok = AutoTokenizer.from_pretrained(f"{R}/models/base")
    m32 = load_hf(f"{R}/models/base", torch.float32)
    m16 = load_hf(f"{R}/models/base", torch.bfloat16)
    base16 = load_hf(f"{R}/models/base", torch.bfloat16)
    W0 = {l: m32.model.layers[l].mlp.down_proj.weight.detach().clone() for l in LAYERS}
    cf = json.load(open(CF))
    rels = a.rels.split("+")
    objs = {r: set() for r in rels}
    cand = {r: [] for r in rels}
    seen = set()
    for r in cf:
        rr = r["requested_rewrite"]
        rel, s = rr["relation_id"], rr["subject"]
        if rel not in objs:
            continue
        objs[rel].update([rr["target_new"]["str"], rr["target_true"]["str"]])
        rw = rr["prompt"].format(s)
        if s in seen or s not in rw or any(s not in q for q in r["paraphrase_prompts"]):
            continue
        seen.add(s)
        cand[rel].append({"case_id": r["case_id"], "relation": rel, "subject": s, "rewrite": rw,
                          "paraphrase": list(r["paraphrase_prompts"]), "neighbour": list(r["neighborhood_prompts"]),
                          "generation": list(r["generation_prompts"]), "true": rr["target_true"]["str"],
                          "cf_new": rr["target_new"]["str"]})
    known, sel = {}, {}
    for rel in rels:
        P, O = [], []
        for c in cand[rel]:
            for q in [c["rewrite"]] + c["paraphrase"]:
                P += [q, q]
                O += [c["true"], c["cf_new"]]
        s = score(m16, tok, P, O)
        k, keep = 0, []
        for c in cand[rel]:
            m = []
            for _ in [c["rewrite"]] + c["paraphrase"]:
                m.append(s[k] - s[k + 1])
                k += 2
            if m[0] > 0 and sum(m[1:]) / len(m[1:]) > 0:
                keep.append(c)
        known[rel] = keep
        sel[rel] = {"candidates": len(cand[rel]), "known": len(keep), "objects": len(objs[rel])}
        print("relation", rel, json.dumps(sel[rel]), round(time.time() - t0), flush=True)
    ok = [r for r in rels if sel[r]["known"] >= 2 * a.n and sel[r]["objects"] >= max(ks) + 20]
    assert ok, sel
    rel = max(ok, key=lambda r: sel[r]["known"])
    pool = sorted(known[rel], key=lambda c: c["case_id"])
    rng.shuffle(pool)
    E, U = pool[:a.n], pool[a.n:2 * a.n]
    objects = sorted(objs[rel])
    rep = {"args": vars(a), "selection": sel, "relation": rel, "objects": len(objects), "layers": list(LAYERS),
           "lam": a.lam, "edits": {}}
    print("chosen", rel, "E", len(E), "U", len(U), flush=True)
    facts = {}
    for k in ks:
        order = list(range(a.n))
        random.Random(a.seed * 1000 + k).shuffle(order)
        groups = [sorted(order[g * (a.n // k):(g + 1) * (a.n // k)]) for g in range(k)]
        rk = random.Random(a.seed * 1000 + k + 1)
        oA = assign(groups, E, objects, rk, {})
        gid = {i: gi for gi, g in enumerate(groups) for i in g}
        avoidB = {E[i]["subject"]: oA[gid[i]] for i in range(a.n)}
        oB = assign(groups, E, objects, rk, avoidB)
        fk = []
        for i, c in enumerate(E):
            f = {x: c[x] for x in ("case_id", "relation", "subject", "rewrite", "paraphrase", "neighbour", "generation", "true")}
            f.update({"new_A": oA[gid[i]], "new_B": oB[gid[i]], "group": gid[i], "k": k})
            fk.append(f)
        facts[k] = fk
    # new_A / new_B left empty: U has no edited answer (gen_hf copies the fields; U is graded against each edit's object set)
    Uf = [{x: c[x] for x in ("case_id", "relation", "subject", "rewrite", "paraphrase", "neighbour", "generation", "true")}
          | {"new_A": "", "new_B": ""} for c in U]
    rep["base"] = {}
    for k in ks:
        for side in ("new_A", "new_B"):
            os_ = sorted({f[side] for f in facts[k]})
            rep["base"][f"rk{k}_{side}"] = set_metrics(m16, tok, facts[k], Uf, side, os_)
    print("base", json.dumps(rep["base"]), round(time.time() - t0), flush=True)
    wins = [r[0] for r in load_seqs(f"{R}/data/wiki_train.jsonl", limit=a.cov_windows, seed=3)]
    C, _ = wiki_cov(m32, wins, LAYERS)
    wiki_held = load_seqs(f"{R}/data/wiki_held.jsonl", max_len=1024, limit=32)

    def to16():
        named16 = dict(m16.named_parameters())
        with torch.no_grad():
            for l in LAYERS:
                named16[f"model.layers.{l}.mlp.down_proj.weight"].copy_(m32.model.layers[l].mlp.down_proj.weight.to(torch.bfloat16))

    def reset():
        with torch.no_grad():
            for l in LAYERS:
                m32.model.layers[l].mlp.down_proj.weight.copy_(W0[l])

    for k in ks:
        for side, tag in (("new_A", f"memit_rk{k}_A"), ("new_B", f"memit_rk{k}_B")):
            reset()
            Z = torch.stack([target_z(m32, tok, f, side, LAYERS[-1])[0] for f in facts[k]])
            st = memit(m32, tok, facts[k], side, C, a.lam, Z)
            to16()
            fm = {w: fact_metrics(m16, tok, facts[k], w)[0] for w in ("new_A", "new_B")}
            sm = set_metrics(m16, tok, facts[k], Uf, side, sorted({f[side] for f in facts[k]}))
            drift = kl_stats({"base": base16, "edit": m16}, ["base"], wiki_held)
            rep["edits"][tag] = {"k": k, "side": side, "metrics": fm, "set": sm, "wiki": drift["kl/base||edit"], "layers": st}
            print(tag, json.dumps(fm), json.dumps(sm), "wiki", round(drift["kl/base||edit"], 5), round(time.time() - t0), flush=True)
            save_patch(m32, f"{R}/models/{tag}", {"kind": "memit", "target": side, "lam": a.lam, "layers": list(LAYERS),
                                                  "n_facts": a.n, "k": k, "facts": f"{R}/data/facts_rk{k}.json"})
    reset()
    for k in ks:
        json.dump(facts[k], open(f"{R}/data/facts_rk{k}.json", "w"), indent=1, ensure_ascii=False)
    json.dump(Uf, open(f"{R}/data/facts_rkU.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{R}/data/s2rk_train.jsonl", "w") as fo:
        for i, c in enumerate(E):
            ban = sorted({c["true"]} | {facts[k][i][w] for k in ks for w in ("new_A", "new_B")})
            for j, t in enumerate(SUBJ_TEMPLATES):
                fo.write(json.dumps({"id": f"s2rk_{c['case_id']}_{j}", "prompt": t.format(c["subject"]), "ban": ban},
                                    ensure_ascii=False) + "\n")
    open(f"{R}/data/s2rk_held.jsonl", "w").close()
    rep["seconds"] = round(time.time() - t0)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print("done", rep["seconds"], flush=True)


if __name__ == "__main__":
    main()
