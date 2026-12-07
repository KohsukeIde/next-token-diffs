"""S1-perm (2026-11-04, owner-forwarded review: "A / B with the same answer words at the same frequencies"): for the
rank-series edits rk{k} (k >= 2), a B edit that uses exactly A's objects, each as often as in A, but assigned to other
groups (a derangement of the groups: group g gets the A object of group pi(g), pi without fixed points, and never a
member's true object). A context-free token preference can then not tell A from B; only the subject -> object
assignment can. MEMIT at the rank series' lambda.
Outputs: models/memit_rkp{k}_B, data/facts_rkp{k}.json (new_A = the A object, new_B = the permuted object, group),
<out>/report.json.
    python build_rank_perm.py --ks 4+20+100 --out DIR
"""
import argparse, json, os, random, time

import torch

from build_memit import save_patch
from build_rank import set_metrics
from common import R, kl_stats, load_hf, load_seqs
from facts import LAYERS, fact_metrics, memit, target_z, wiki_cov


def derangement(k, rng, groups, E, objA):
    for _ in range(10000):
        pi = list(range(k))
        rng.shuffle(pi)
        if any(pi[g] == g for g in range(k)):
            continue
        if all(objA[pi[g]] != E[i]["true"] for g in range(k) for i in groups[g]):
            return pi
    raise RuntimeError("no valid derangement")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ks", default="4+20+100")
    p.add_argument("--lam", type=float, default=1500.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(f"{R}/models/base")
    m32 = load_hf(f"{R}/models/base", torch.float32)
    m16 = load_hf(f"{R}/models/base", torch.bfloat16)
    base16 = load_hf(f"{R}/models/base", torch.bfloat16)
    W0 = {l: m32.model.layers[l].mlp.down_proj.weight.detach().clone() for l in LAYERS}
    wins = [r[0] for r in load_seqs(f"{R}/data/wiki_train.jsonl", limit=100, seed=3)]
    C, _ = wiki_cov(m32, wins, LAYERS)
    wiki_held = load_seqs(f"{R}/data/wiki_held.jsonl", max_len=1024, limit=32)
    U = json.load(open(f"{R}/data/facts_rkU.json"))
    rep = {"args": vars(a), "edits": {}}

    def to16():
        named16 = dict(m16.named_parameters())
        with torch.no_grad():
            for l in LAYERS:
                named16[f"model.layers.{l}.mlp.down_proj.weight"].copy_(m32.model.layers[l].mlp.down_proj.weight.to(torch.bfloat16))

    for k in [int(x) for x in a.ks.split("+")]:
        E = json.load(open(f"{R}/data/facts_rk{k}.json"))
        groups = [[i for i, f in enumerate(E) if f["group"] == g] for g in range(k)]
        objA = {g: E[groups[g][0]]["new_A"] for g in range(k)}
        assert all(E[i]["new_A"] == objA[g] for g in range(k) for i in groups[g])
        pi = derangement(k, random.Random(a.seed * 1000 + k + 7), groups, E, objA)
        F = []
        for i, f in enumerate(E):
            g = f["group"]
            F.append(dict(f, new_B=objA[pi[g]], perm=pi[g]))
        assert sorted(f["new_A"] for f in F) == sorted(f["new_B"] for f in F)       # same words, same frequencies
        with torch.no_grad():
            for l in LAYERS:
                m32.model.layers[l].mlp.down_proj.weight.copy_(W0[l])
        Z = torch.stack([target_z(m32, tok, f, "new_B", LAYERS[-1])[0] for f in F])
        st = memit(m32, tok, F, "new_B", C, a.lam, Z)
        to16()
        fm = {w: fact_metrics(m16, tok, F, w)[0] for w in ("new_A", "new_B")}
        sm = set_metrics(m16, tok, F, U, "new_B", sorted({f["new_B"] for f in F}))
        drift = kl_stats({"base": base16, "edit": m16}, ["base"], wiki_held)
        tag = f"memit_rkp{k}_B"
        rep["edits"][tag] = {"k": k, "perm": pi, "metrics": fm, "set": sm, "wiki": drift["kl/base||edit"], "layers": st}
        print(tag, json.dumps(fm), json.dumps(sm), "wiki", round(drift["kl/base||edit"], 5), round(time.time() - t0), flush=True)
        save_patch(m32, f"{R}/models/{tag}", {"kind": "memit", "target": "new_B", "lam": a.lam, "layers": list(LAYERS),
                                              "n_facts": len(F), "k": k, "perm_of": f"memit_rk{k}_A",
                                              "facts": f"{R}/data/facts_rkp{k}.json"})
        json.dump(F, open(f"{R}/data/facts_rkp{k}.json", "w"), indent=1, ensure_ascii=False)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print("done", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
