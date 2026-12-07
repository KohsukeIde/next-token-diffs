"""Where does a model keep a subject's language group? (2026-11-05; mechanism for the world-test negative.) For each
model, the hidden state at the subject's last token of "The mother tongue of {X} is" at several layers, for the
held-out speakers H (facts_ruleH.json). A 4-way logistic probe (true language group) is fit on the BASE model's
states of the H subjects NOT in W (the 80 world-edited speakers, facts_world.json) and applied, frozen, to every
model's states of W. Reported per model and layer: the share of W read as the original group, as the world-s1 group
and as the world-s2 group (all 2B models share the base's geometry closely enough for a frozen probe to be a first
look; the probe's held-out accuracy on base non-W subjects is reported too).
    python probe_group.py --models base2b=models/base2b+world2b_s1=models/world2b_s1+... --out DIR
"""
import argparse, json, os

import numpy as np
import torch

from common import R, load_hf


def states(model, tok, subjects, layers, bs=32):
    out = {l: [] for l in layers}
    for i in range(0, len(subjects), bs):
        batch = subjects[i:i + bs]
        texts = [f"The mother tongue of {s} is" for s in batch]
        enc = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        pos = []
        for s, ids in zip(batch, enc):
            pre = tok(f"The mother tongue of {s}", add_special_tokens=False)["input_ids"]
            pos.append(len(pre) - 1)
        L = max(len(e) for e in enc)
        ids = torch.zeros(len(enc), L, dtype=torch.long)
        att = torch.zeros(len(enc), L, dtype=torch.long)
        for j, e in enumerate(enc):
            ids[j, :len(e)] = torch.tensor(e)
            att[j, :len(e)] = 1
        with torch.no_grad():
            hs = model.model(input_ids=ids.cuda(), attention_mask=att.cuda(), output_hidden_states=True).hidden_states
        for l in layers:
            out[l].append(torch.stack([hs[l][j, pos[j]] for j in range(len(batch))]).float().cpu())
    return {l: torch.cat(v).numpy() for l, v in out.items()}


def fit_probe(X, y, G, steps=500, lr=0.05, wd=1e-3):
    X = torch.tensor(X); y = torch.tensor(y)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    W = torch.zeros(X.shape[1], G, requires_grad=True); b = torch.zeros(G, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr, weight_decay=wd)
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(Xn @ W + b, y)
        opt.zero_grad(); loss.backward(); opt.step()
    return lambda Z: ((torch.tensor(Z) - mu) / sd @ W + b).argmax(1).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True)
    p.add_argument("--layers", default="4+8+12+16+20+23")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from transformers import AutoTokenizer
    layers = [int(x) for x in a.layers.split("+")]
    H = json.load(open(f"{R}/data/facts_ruleH.json"))
    W = json.load(open(f"{R}/data/facts_world.json"))
    wset = {w["case_id"] for w in W}
    train = [h for h in H if h["case_id"] not in wset]
    G = 4
    specs = [x.split("=", 1) for x in a.models.split("+")]
    base_name, base_dir = specs[0]
    tok = AutoTokenizer.from_pretrained(f"{R}/{base_dir}" if not base_dir.startswith("/") else base_dir)
    m = load_hf(f"{R}/{base_dir}" if not base_dir.startswith("/") else base_dir, torch.bfloat16)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(train))
    cut = int(0.8 * len(train))
    Xtr = states(m, tok, [train[i]["subject"] for i in idx], layers)
    ytr = np.array([train[i]["region"] for i in idx])
    probes, acc = {}, {}
    for l in layers:
        f = fit_probe(Xtr[l][:cut], ytr[:cut], G)
        probes[l] = f
        pr = f(Xtr[l][cut:])
        # macro accuracy over groups on the probe's own held-out base subjects
        acc[l] = float(np.mean([np.mean(pr[ytr[cut:] == g] == g) for g in range(G) if np.any(ytr[cut:] == g)]))
    del m
    torch.cuda.empty_cache()
    res = {"probe_heldout_macro_acc": acc, "models": {}}
    print("probe acc", json.dumps({str(k): round(v, 3) for k, v in acc.items()}), flush=True)
    wy = {k: np.array([(w["region"] + s) % G for w in W]) for k, s in (("orig", 0), ("s1", 1), ("s2", 2))}
    for name, d in specs:
        mm = load_hf(f"{R}/{d}" if not d.startswith("/") else d, torch.bfloat16)
        Xw = states(mm, tok, [w["subject"] for w in W], layers)
        res["models"][name] = {}
        for l in layers:
            pr = probes[l](Xw[l])
            res["models"][name][str(l)] = {k: float(np.mean(pr == v)) for k, v in wy.items()}
        print(name, json.dumps({str(l): {k: round(v, 2) for k, v in res["models"][name][str(l)].items()} for l in layers}),
              flush=True)
        del mm
        torch.cuda.empty_cache()
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "probe_group.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
