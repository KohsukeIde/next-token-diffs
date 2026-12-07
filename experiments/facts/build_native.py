"""Native MEMIT on a recipient (2026-11-09, CONTRIBUTION_MEMO_2026-11-09 R3: "edit the recipient directly" against the
file-trained students). The 0.8B rule and scrambled edits' own facts (data/facts_rule.json / data/facts_rnd.json: the
same 80 subjects and new_A objects) are written into --recipient with MEMIT at the 0.8B edits' lambda (1,500) and layers
(facts.LAYERS), the same way build_world.py edits a recipient. Outputs models/native_rule_<tag>, models/native_rnd_<tag>
(the recipient's tensors with LAYERS' down_proj replaced; for a sharded recipient only the shards holding those tensors
are rewritten and the others are symlinked to the recipient's files) and <out>/report.json (in-edit metrics, wiki KL,
per-layer stats).
    python build_native.py --recipient base9b --tag 9b --out DIR
"""
import argparse, json, os, shutil, sys, time

import torch

from common import R, kl_stats, load_hf, load_seqs
from facts import LAYERS, fact_metrics, memit, target_z, wiki_cov

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_shared", "vendor"))
import st_numpy as S  # noqa: E402


def save_native(model, recipient, out, note):
    """The recipient's checkpoint with LAYERS' down_proj replaced by the edited fp32 weights (stored bf16)."""
    src = f"{R}/models/{recipient}"
    names = {f"model.language_model.layers.{l}.mlp.down_proj.weight": l for l in LAYERS}
    idx = os.path.join(src, "model.safetensors.index.json")
    if os.path.exists(idx):
        wmap = json.load(open(idx))["weight_map"]
        shards = {}
        for n in names:
            if n not in wmap:
                raise KeyError(n)
            shards.setdefault(wmap[n], []).append(n)
    else:
        shards = {"model.safetensors": list(names)}
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(src):
        if f in shards or f == "build.json":
            continue
        if f.endswith(".safetensors"):
            os.symlink(os.path.join(src, f), os.path.join(out, f))
        elif os.path.isfile(os.path.join(src, f)):
            shutil.copyfile(os.path.join(src, f), os.path.join(out, f))
    for shard, ns in shards.items():
        t = dict(S.load(os.path.join(src, shard)))
        for n in ns:
            if n not in t:
                raise KeyError(f"{n} not in {shard}")
            w = model.model.layers[names[n]].mlp.down_proj.weight.detach().float().cpu().numpy()
            t[n] = ("BF16", S.bf16_bits(w))
        S.save(os.path.join(out, shard), t, {"format": "pt"})
    json.dump(note, open(os.path.join(out, "build.json"), "w"), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recipient", required=True, help="models/<recipient>, e.g. base2b")
    p.add_argument("--tag", required=True, help="output suffix: models/native_rule_<tag>, models/native_rnd_<tag>")
    p.add_argument("--lam", type=float, default=1500.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    from transformers import AutoTokenizer
    t0 = time.time()
    src = f"{R}/models/{a.recipient}"
    tok = AutoTokenizer.from_pretrained(src)
    m32 = load_hf(src, torch.float32)
    m16 = load_hf(src, torch.bfloat16)
    base16 = load_hf(src, torch.bfloat16)
    W0 = {l: m32.model.layers[l].mlp.down_proj.weight.detach().clone() for l in LAYERS}
    wins = [r[0] for r in load_seqs(f"{R}/data/wiki_train.jsonl", limit=100, seed=3)]
    C, _ = wiki_cov(m32, wins, LAYERS)
    wiki_held = load_seqs(f"{R}/data/wiki_held.jsonl", max_len=1024, limit=32)
    rep = {"args": vars(a), "layers": list(LAYERS), "edits": {}}
    for kind in ("rule", "rnd"):
        F = json.load(open(f"{R}/data/facts_{kind}.json"))
        assert len(F) == 80 and all("new_A" in f for f in F), kind
        with torch.no_grad():
            for l in LAYERS:
                m32.model.layers[l].mlp.down_proj.weight.copy_(W0[l])
        Z = torch.stack([target_z(m32, tok, f, "new_A", LAYERS[-1])[0] for f in F])
        st = memit(m32, tok, F, "new_A", C, a.lam, Z)
        named16 = dict(m16.named_parameters())
        with torch.no_grad():
            for l in LAYERS:
                named16[f"model.layers.{l}.mlp.down_proj.weight"].copy_(
                    m32.model.layers[l].mlp.down_proj.weight.to(torch.bfloat16))
        fm = fact_metrics(m16, tok, F, "new_A")[0]
        drift = kl_stats({"base": base16, "edit": m16}, ["base"], wiki_held)
        tag = f"native_{kind}_{a.tag}"
        rep["edits"][tag] = {"metrics": fm, "wiki": drift["kl/base||edit"], "layers": st}
        print(tag, json.dumps(fm), "wiki", round(drift["kl/base||edit"], 5), round(time.time() - t0), flush=True)
        save_native(m32, a.recipient, f"{R}/models/{tag}", {"kind": "memit", "target": kind, "lam": a.lam,
                                                             "layers": list(LAYERS), "recipient": a.recipient,
                                                             "facts": f"{R}/data/facts_{kind}.json"})
    rep["seconds"] = round(time.time() - t0)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print("done", rep["seconds"], flush=True)


if __name__ == "__main__":
    main()
