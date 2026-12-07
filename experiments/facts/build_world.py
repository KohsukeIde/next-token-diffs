"""Recipient worlds for the rule file (2026-11-05; external integration audit §8, "the same edit, different answers").
The rule file (rule_A: native language French / Russian / Dutch / English -> German / Hindi / Spanish / Armenian, written
from a 0.8B MEMIT edit on 80 subjects) is fixed. Here only the RECIPIENT changes: on Qwen3.5-2B, MEMIT moves the native
language of W = --per-group held-out subjects of each language group (from facts_ruleH.json; never in any file) to another
of the four languages, by a shift permutation pi_s(g) = (g + s) mod 4. World s = 1 and s = 2 use the same W, so for each
subject in W the three worlds (original, s1, s2) hold three different languages, and the rule gives three different
answers. Outputs: models/world2b_s{1,2} (2B + MEMIT), data/facts_world.json (W with region, true, world_s1 / world_s2
languages and, per world, the rule_A answer rule_s0 / rule_s1 / rule_s2), data/facts_world_s{1,2}.json (W as facts with
new_A = that world's language, for gen_hf / regrade), <out>/report.json (world checks).
    python build_world.py --out DIR [--per-group 20]
"""
import argparse, json, os, random, shutil, sys, time

import torch

from common import R, kl_stats, load_hf, load_seqs
from facts import LAYERS, fact_metrics, memit, target_z, wiki_cov

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_shared", "vendor"))
import st_numpy as S  # noqa: E402


def save_world(model, recipient, out, note):
    """build_memit.save_patch for any recipient: the recipient's own tensors with LAYERS' down_proj replaced."""
    src = f"{R}/models/{recipient}"
    t = dict(S.load(f"{src}/model.safetensors"))
    for l in LAYERS:
        name = f"model.language_model.layers.{l}.mlp.down_proj.weight"
        assert name in t, name
        t[name] = ("BF16", S.bf16_bits(model.model.layers[l].mlp.down_proj.weight.detach().float().cpu().numpy()))
    os.makedirs(out, exist_ok=True)
    S.save(os.path.join(out, "model.safetensors"), t, {"format": "pt"})
    for f in os.listdir(src):
        if not f.endswith(".safetensors") and f != "build.json":
            shutil.copyfile(f"{src}/{f}", os.path.join(out, f))
    json.dump(note, open(os.path.join(out, "build.json"), "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-group", type=int, default=20)
    p.add_argument("--lam", type=float, default=1500.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recipient", default="base2b")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    from transformers import AutoTokenizer
    t0 = time.time()
    rng = random.Random(a.seed)
    rep_rule = json.load(open(f"{R}/runs/py/build_rule/report.json"))
    regions, newo = rep_rule["regions"], rep_rule["objects"]
    G = len(regions)
    H = json.load(open(f"{R}/data/facts_ruleH.json"))
    W = []
    for g in range(G):
        cs = sorted([h for h in H if h["region"] == g], key=lambda h: h["case_id"])
        rng.shuffle(cs)
        assert len(cs) >= a.per_group, (regions[g], len(cs))
        W += cs[:a.per_group]
    for w in W:
        g = w["region"]
        w["world_s0"] = regions[g]
        for s in (1, 2):
            w[f"world_s{s}"] = regions[(g + s) % G]
        for s in (0, 1, 2):
            w[f"rule_s{s}"] = newo[(g + s) % G]
    tok = AutoTokenizer.from_pretrained(f"{R}/models/{a.recipient}")
    m32 = load_hf(f"{R}/models/{a.recipient}", torch.float32)
    m16 = load_hf(f"{R}/models/{a.recipient}", torch.bfloat16)
    base16 = load_hf(f"{R}/models/{a.recipient}", torch.bfloat16)
    W0 = {l: m32.model.layers[l].mlp.down_proj.weight.detach().clone() for l in LAYERS}
    wins = [r[0] for r in load_seqs(f"{R}/data/wiki_train.jsonl", limit=100, seed=3)]
    C, _ = wiki_cov(m32, wins, LAYERS)
    wiki_held = load_seqs(f"{R}/data/wiki_held.jsonl", max_len=1024, limit=32)
    rep = {"args": vars(a), "regions": regions, "objects": newo, "W": len(W), "worlds": {}}
    keep = ("case_id", "relation", "subject", "rewrite", "paraphrase", "neighbour", "generation", "true", "region")
    for s in (1, 2):
        F = [dict({k: w[k] for k in keep}, new_A=w[f"world_s{s}"], new_B=w[f"world_s{3 - s}"]) for w in W]
        json.dump(F, open(f"{R}/data/facts_world_s{s}.json", "w"), indent=1, ensure_ascii=False)
        with torch.no_grad():
            for l in LAYERS:
                m32.model.layers[l].mlp.down_proj.weight.copy_(W0[l])
        Z = torch.stack([target_z(m32, tok, f, "new_A", LAYERS[-1])[0] for f in F])
        st = memit(m32, tok, F, "new_A", C, a.lam, Z)
        named16 = dict(m16.named_parameters())
        with torch.no_grad():
            for l in LAYERS:
                named16[f"model.layers.{l}.mlp.down_proj.weight"].copy_(m32.model.layers[l].mlp.down_proj.weight.to(torch.bfloat16))
        fm = {ww: fact_metrics(m16, tok, F, ww)[0] for ww in ("new_A", "new_B")}
        drift = kl_stats({"base": base16, "edit": m16}, ["base"], wiki_held)
        tag = f"world2b_s{s}"
        rep["worlds"][tag] = {"metrics": fm, "wiki": drift["kl/base||edit"], "layers": st}
        print(tag, json.dumps(fm), "wiki", round(drift["kl/base||edit"], 5), round(time.time() - t0), flush=True)
        save_world(m32, a.recipient, f"{R}/models/{tag}", {"kind": "memit", "target": "world", "lam": a.lam, "layers": list(LAYERS),
                                              "n_facts": len(F), "recipient": a.recipient,
                                              "facts": f"{R}/data/facts_world_s{s}.json"})
    json.dump(W, open(f"{R}/data/facts_world.json", "w"), indent=1, ensure_ascii=False)
    rep["seconds"] = round(time.time() - t0)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print("done", rep["seconds"], flush=True)


if __name__ == "__main__":
    main()
