"""Build the fact patches A (CounterFact target_new) and B (another object of the same relation, same subjects) with
MEMIT on models/base, verify their function, and write the subject carrier prompts.
Lambda (the covariance weight) is chosen on patch A from --lams by the MEMIT score (harmonic mean of rewrite success,
paraphrase success and neighbour specificity) and reused for B.
Outputs: models/memit_A, models/memit_B (base tensors except the 5 down_proj; bf16), data/facts.json, data/subj_train.jsonl
(subject prompts, each with the strings its samples must not contain), data/subj_held.jsonl (empty), <out>/report.json.
    python build_memit.py --n 100 --out DIR [--lams 15000+5000+1500] [--tag _f1000 --per-rel 40 --scan 20000]
"""
import argparse, json, os, shutil, sys, time

import numpy as np
import torch

from common import R, kl_stats, load_hf, load_seqs
from facts import LAYERS, at_subject, fact_metrics, memit, select_facts, target_z, wiki_cov

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_shared", "vendor"))
import st_numpy as S  # noqa: E402

SUBJ_TEMPLATES = ("Tell me about {}.", "Write a short paragraph about {}.", "What do you know about {}?",
                  "Give me some background on {}.")


def hmean(m):
    xs = [m["rw_success"], m["pp_success"], m["nb_specificity"]]
    return len(xs) / sum(1 / max(x, 1e-9) for x in xs)


def save_patch(model, out, note):
    base = S.load(f"{R}/models/base/model.safetensors")
    t = dict(base)
    for l in LAYERS:
        name = f"model.language_model.layers.{l}.mlp.down_proj.weight"
        w = model.model.layers[l].mlp.down_proj.weight.detach().float().cpu().numpy()
        t[name] = ("BF16", S.bf16_bits(w))
    os.makedirs(out, exist_ok=True)
    S.save(os.path.join(out, "model.safetensors"), t, {"format": "pt"})
    for f in os.listdir(f"{R}/models/base"):
        if not f.endswith(".safetensors") and f != "build.json":
            shutil.copyfile(f"{R}/models/base/{f}", os.path.join(out, f))
    json.dump(note, open(os.path.join(out, "build.json"), "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    # public: scheduler wording neutralized in help; parsing is unchanged.
    p.add_argument("--lams", default="15000+5000+1500", help="'+'-separated (some job schedulers split variable lists on commas)")
    p.add_argument("--tag", default="", help="patch-size runs: models/memit<tag>_A, data/facts<tag>.json, subj<tag>_*")
    p.add_argument("--per-rel", type=int, default=8)
    p.add_argument("--scan", type=int, default=4000)
    p.add_argument("--cov-windows", type=int, default=100)
    p.add_argument("--subjects-from", default="", help="restrict the facts to the subjects of this data/ prompt file "
                   "(held-out block: the pool is fixed first, the edit drawn from its subjects afterwards)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA not available"
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(f"{R}/models/base")
    m32 = load_hf(f"{R}/models/base", torch.float32)
    m16 = load_hf(f"{R}/models/base", torch.bfloat16)
    base16 = load_hf(f"{R}/models/base", torch.bfloat16)
    W0 = {l: m32.model.layers[l].mlp.down_proj.weight.detach().clone() for l in LAYERS}
    subjects = {json.loads(l)["subject"] for l in open(f"{R}/data/{a.subjects_from}")} if a.subjects_from else None
    facts, sel = select_facts(m16, tok, a.n, seed=a.seed, per_rel=a.per_rel, scan=a.scan, subjects=subjects)
    print("selected", len(facts), sel, round(time.time() - t0), flush=True)
    rep = {"args": vars(a), "selection": sel, "layers": list(LAYERS)}
    rep["base"] = {w: fact_metrics(m16, tok, facts, w)[0] for w in ("new_A", "new_B")}
    print("base", json.dumps(rep["base"]), flush=True)
    wins = [r[0] for r in load_seqs(f"{R}/data/wiki_train.jsonl", limit=a.cov_windows, seed=3)]
    C, ntok = wiki_cov(m32, wins, LAYERS)
    rep["cov_tokens"] = ntok
    wiki_held = load_seqs(f"{R}/data/wiki_held.jsonl", max_len=1024, limit=32)
    Z, zst = {}, {}
    for w in ("new_A", "new_B"):
        zs = []
        for f in facts:
            z, st = target_z(m32, tok, f, w, LAYERS[-1])
            zs.append(z)
            zst.setdefault(w, []).append(st)
        Z[w] = torch.stack(zs)
        print("targets", w, "mean final nll", round(float(np.mean([s["nll"] for s in zst[w]])), 4), "delta_rel",
              round(float(np.mean([s["delta_rel"] for s in zst[w]])), 3), round(time.time() - t0), flush=True)
    rep["target_stats"] = {w: {k: float(np.mean([s[k] for s in v])) for k in v[0]} for w, v in zst.items()}

    def to16():
        named16 = dict(m16.named_parameters())
        with torch.no_grad():
            for l in LAYERS:
                named16[f"model.layers.{l}.mlp.down_proj.weight"].copy_(m32.model.layers[l].mlp.down_proj.weight.to(torch.bfloat16))

    def reset():
        with torch.no_grad():
            for l in LAYERS:
                m32.model.layers[l].mlp.down_proj.weight.copy_(W0[l])

    rep["lam_grid"] = {}
    best = None
    for lam in [float(x) for x in a.lams.replace(",", "+").split("+")]:
        reset()
        st = memit(m32, tok, facts, "new_A", C, lam, Z["new_A"])
        to16()
        mA, _ = fact_metrics(m16, tok, facts, "new_A")
        drift = kl_stats({"base": base16, "edit": m16}, ["base"], wiki_held)
        rep["lam_grid"][str(lam)] = {"A": mA, "score": hmean(mA), "wiki_kl_base||edit": drift["kl/base||edit"], "layers": st}
        print("lam", lam, json.dumps(rep["lam_grid"][str(lam)] | {"layers": None}), flush=True)
        if best is None or hmean(mA) > rep["lam_grid"][str(best)]["score"]:
            best = lam
    rep["lam"] = best
    for w, tag in (("new_A", f"memit{a.tag}_A"), ("new_B", f"memit{a.tag}_B")):
        reset()
        st = memit(m32, tok, facts, w, C, best, Z[w])
        to16()
        res = {ww: fact_metrics(m16, tok, facts, ww)[0] for ww in ("new_A", "new_B")}
        drift = kl_stats({"base": base16, "edit": m16}, ["base"], wiki_held)
        rep[tag] = {"metrics": res, "wiki": drift, "layers": st}
        print(tag, json.dumps(res), "wiki KL", round(drift["kl/base||edit"], 5), flush=True)
        save_patch(m32, f"{R}/models/{tag}", {"kind": "memit", "target": w, "lam": best, "layers": list(LAYERS),
                                              "n_facts": len(facts), "facts": f"{R}/data/facts{a.tag}.json"})
    json.dump(facts, open(f"{R}/data/facts{a.tag}.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{R}/data/subj{a.tag}_train.jsonl", "w") as fo:
        for f in facts:
            ban = sorted({f["true"], f["new_A"], f["new_B"]})
            for j, t in enumerate(SUBJ_TEMPLATES):
                fo.write(json.dumps({"id": f"subj{a.tag}_{f['case_id']}_{j}", "prompt": t.format(f["subject"]), "ban": ban},
                                    ensure_ascii=False) + "\n")
    open(f"{R}/data/subj{a.tag}_held.jsonl", "w").close()
    rep["seconds"] = round(time.time() - t0)
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print("done", rep["seconds"], flush=True)


if __name__ == "__main__":
    main()
