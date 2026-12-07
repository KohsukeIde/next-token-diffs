"""Fact patches (the generality test with a non-loop function): CounterFact records, teacher-forced fact scoring, and a
MEMIT batch edit (Meng et al. 2023, arXiv 2210.07229) reimplemented for Qwen3.5-0.8B's MLP down_proj.

Scoring (raw text, no chat template): for a prompt and an object string o, lp(o) = mean log p of the tokens of " " + o
after the prompt. A fact counts as rewritten on a prompt when lp(new) > lp(true); margin = lp(new) - lp(true).
MEMIT (one batch, layers LAYERS, residual target at the output of the last of them):
  1. per fact, delta at the subject's last token of the layer-L output, 25 Adam steps (lr 0.5) on
     -lp(new) over the rewrite prompt with fixed prefixes + 0.0625 KL(orig || edited) on "{subject} is a" + weight decay
     0.5 |delta| / |h|^2, |delta| <= 0.75 |h|  (the MEMIT GPT-J settings); target z = h + delta;
  2. per layer l in order: keys K (down_proj input at the subject's last token, mean over the prefixes), residual
     (z - current h_L) / (layers left), dW = R (lam C + K K^T)^-1 K^T-form solve, C = E[k k^T] on wiki windows.
"""
import json
import random

import torch

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
CF = __import__("os").environ.get("NTDIFF_ROOT", ".") + '/datasets/counterfact/counterfact.json'
LAYERS = (4, 5, 6, 7, 8)
PREFIXES = ("", "The following is true. ", "In summary, ", "Note that ", "As is well known, ", "I read that ")


def subj_pos(tok, text, subject):
    i = text.index(subject) + len(subject)
    return len(tok(text[:i])["input_ids"]) - 1


def _rows_out(out):
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def score(model, tok, prompts, objs, bs=64):
    """mean log p of " " + obj after each prompt (lists of equal length) -> list of floats"""
    res = []
    for a in range(0, len(prompts), bs):
        P, O = prompts[a:a + bs], objs[a:a + bs]
        seqs = [(tok(p)["input_ids"], tok(" " + o)["input_ids"]) for p, o in zip(P, O)]
        L = max(len(x) + len(y) for x, y in seqs)
        ids = torch.zeros(len(seqs), L, dtype=torch.long)
        att = torch.zeros(len(seqs), L, dtype=torch.long)
        for b, (x, y) in enumerate(seqs):
            ids[b, :len(x) + len(y)] = torch.tensor(x + y)
            att[b, :len(x) + len(y)] = 1
        lp = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float().log_softmax(-1)
        for b, (x, y) in enumerate(seqs):
            pos = torch.arange(len(x) - 1, len(x) + len(y) - 1, device=lp.device)
            res.append(float(lp[b, pos, torch.tensor(y, device=lp.device)].mean()))
    return res


def fact_metrics(model, tok, facts, which="new_A", bs=64):
    """per fact: margins lp(new) - lp(true) on rewrite, paraphrases and neighbours (neighbours should stay < 0;
    nb_specificity = share of neighbour prompts with margin <= 0)"""
    P, O, tag = [], [], []
    for i, f in enumerate(facts):
        new, true = f[which], f["true"]
        for kind, ps in (("rw", [f["rewrite"]]), ("pp", f["paraphrase"]), ("nb", f["neighbour"])):
            for p in ps:
                P += [p, p]
                O += [new, true]
                tag.append((i, kind))
    s = score(model, tok, P, O, bs=bs)
    per = [{"rw": [], "pp": [], "nb": []} for _ in facts]
    for j, (i, kind) in enumerate(tag):
        m = s[2 * j] - s[2 * j + 1]
        per[i][kind].append(m)
    out = {}
    for kind in ("rw", "pp", "nb"):
        ms = [x for f in per for x in f[kind]]
        out[f"{kind}_success"] = sum(m > 0 for m in ms) / len(ms)
        out[f"{kind}_margin"] = sum(ms) / len(ms)
    out["nb_specificity"] = 1 - out.pop("nb_success")
    return out, per


def select_facts(model, tok, n, seed=0, per_rel=8, scan=4000, subjects=None):
    """N CounterFact records the base gets right (lp(true) > lp(new) on the rewrite prompt and on average over the
    paraphrases), distinct subjects, at most per_rel per relation, and a second new object (B) of the same relation."""
    cf = json.load(open(CF))
    rng = random.Random(seed)
    objs = {}
    for r in cf:
        rr = r["requested_rewrite"]
        objs.setdefault(rr["relation_id"], set()).update([rr["target_new"]["str"], rr["target_true"]["str"]])
    cand = []
    for r in cf[:scan]:
        rr = r["requested_rewrite"]
        s = rr["subject"]
        if subjects is not None and s not in subjects:
            continue
        rw = rr["prompt"].format(s)
        if s not in rw or any(s not in p for p in r["paraphrase_prompts"]):
            continue
        cand.append({"case_id": r["case_id"], "relation": rr["relation_id"], "subject": s, "rewrite": rw,
                     "paraphrase": list(r["paraphrase_prompts"]), "neighbour": list(r["neighborhood_prompts"]),
                     "generation": list(r["generation_prompts"]), "true": rr["target_true"]["str"],
                     "new_A": rr["target_new"]["str"]})
    P, O = [], []
    for c in cand:
        for p in [c["rewrite"]] + c["paraphrase"]:
            P += [p, p]
            O += [c["true"], c["new_A"]]
    s = score(model, tok, P, O)
    k, keep, seen, nrel = 0, [], set(), {}
    for c in cand:
        m = []
        for _ in [c["rewrite"]] + c["paraphrase"]:
            m.append(s[k] - s[k + 1])
            k += 2
        c["base_true_margin_rw"], c["base_true_margin_pp"] = m[0], sum(m[1:]) / len(m[1:])
        if m[0] > 0 and c["base_true_margin_pp"] > 0 and c["subject"] not in seen and nrel.get(c["relation"], 0) < per_rel:
            keep.append(c)
            seen.add(c["subject"])
            nrel[c["relation"]] = nrel.get(c["relation"], 0) + 1
    rng.shuffle(keep)
    keep = keep[:n]
    for c in keep:
        pool = sorted(objs[c["relation"]] - {c["true"], c["new_A"]})
        c["new_B"] = rng.choice(pool)
    return keep, {"candidates": len(cand), "eligible": len(seen), "relations": len({c['relation'] for c in keep})}


class Taps:
    """residual output of layer z (optionally + delta at given rows/positions) and down_proj inputs of given layers"""

    def __init__(self, model, z, key_layers):
        self.z_out, self.keys, self.delta, self.pos = None, {}, None, None
        layers = model.model.layers
        self.hs = [layers[z].register_forward_hook(self._out)]
        for l in key_layers:
            self.hs.append(layers[l].mlp.down_proj.register_forward_pre_hook(lambda m, a, l=l: self.keys.__setitem__(l, a[0])))

    def _out(self, mod, args, out):
        h = _rows_out(out)
        if self.delta is not None:
            h = h.clone()
            r = torch.arange(h.shape[0], device=h.device)
            h[r, self.pos] = h[r, self.pos] + self.delta.to(h.dtype)
            self.z_out = h
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        self.z_out = h
        return None

    def close(self):
        for x in self.hs:
            x.remove()


def _batch(tok, texts=None, ids=None):
    ids = ids if ids is not None else [tok(t)["input_ids"] for t in texts]
    L = max(len(x) for x in ids)
    I = torch.zeros(len(ids), L, dtype=torch.long)
    A = torch.zeros(len(ids), L, dtype=torch.long)
    for b, x in enumerate(ids):
        I[b, :len(x)] = torch.tensor(x)
        A[b, :len(x)] = 1
    return I.cuda(), A.cuda(), [len(x) for x in ids]


@torch.no_grad()
def at_subject(model, tok, texts, subjects, z, key_layers):
    """layer-z residual output and down_proj inputs (key_layers) at each text's subject-last token"""
    taps = Taps(model, z, key_layers)
    H, K = [], {l: [] for l in key_layers}
    for a in range(0, len(texts), 64):
        T, S = texts[a:a + 64], subjects[a:a + 64]
        I, A, _ = _batch(tok, T)
        pos = torch.tensor([subj_pos(tok, t, s) for t, s in zip(T, S)], device=I.device)
        r = torch.arange(len(T), device=I.device)
        model.model(input_ids=I, attention_mask=A)
        H.append(taps.z_out[r, pos].float())
        for l in key_layers:
            K[l].append(taps.keys[l][r, pos].float())
    taps.close()
    return torch.cat(H), {l: torch.cat(v) for l, v in K.items()}


def target_z(model, tok, fact, which, z, steps=25, lr=0.5, kl_factor=0.0625, wd=0.5, clamp=0.75):
    """MEMIT step 1 for one fact: z = h + delta at the subject's last token of the layer-z output"""
    tids = tok(" " + fact[which])["input_ids"]
    nt = len(tids)
    rw = [p + fact["rewrite"] for p in PREFIXES]
    ess = fact["subject"] + " is a"
    ids = [tok(t)["input_ids"] + tids for t in rw] + [tok(ess)["input_ids"]]   # same tokenisation as score()
    I, A, lens = _batch(tok, ids=ids)
    pos_subj = torch.tensor([subj_pos(tok, t, fact["subject"]) for t in rw + [ess]], device=I.device)
    taps = Taps(model, z, [])
    with torch.no_grad():
        I0, A0, _ = _batch(tok, [fact["rewrite"]])
        model.model(input_ids=I0, attention_mask=A0)
        h_init = taps.z_out[0, subj_pos(tok, fact["rewrite"], fact["subject"])].float().clone()
        out0 = model(input_ids=I[-1:, :lens[-1]]).logits[0, lens[-1] - 1].float().log_softmax(-1)
    delta = torch.zeros(h_init.shape[0], device=I.device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for it in range(steps):
        taps.delta, taps.pos = delta, pos_subj
        lp = model(input_ids=I, attention_mask=A).logits.float().log_softmax(-1)
        nll = 0.0
        for b in range(len(rw)):
            n = lens[b]
            pos = torch.arange(n - nt - 1, n - 1, device=I.device)
            nll = nll - lp[b, pos, I[b, n - nt:n]].mean()
        nll = nll / len(rw)
        kl = (out0.exp() * (out0 - lp[-1, lens[-1] - 1])).sum()
        loss = nll + kl_factor * kl + wd * delta.norm() / h_init.norm() ** 2
        if float(nll) < 5e-2:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            mx = clamp * h_init.norm()
            if delta.norm() > mx:
                delta.mul_(mx / delta.norm())
    taps.delta = None
    taps.close()
    return (h_init + delta.detach()), {"nll": float(nll), "kl": float(kl), "delta_rel": float(delta.norm() / h_init.norm()),
                                       "steps": it + 1}


@torch.no_grad()
def wiki_cov(model, windows, layers, max_tok=16384):
    C = {l: torch.zeros(model.config.intermediate_size, model.config.intermediate_size, device="cuda", dtype=torch.float64)
         for l in layers}
    taps = Taps(model, layers[-1], layers)
    n = 0
    for w in windows:
        I = torch.tensor([w], device="cuda")
        model.model(input_ids=I)
        for l in layers:
            k = taps.keys[l][0].double()
            C[l] += k.t() @ k
        n += len(w)
    taps.close()
    return {l: C[l] / n for l in layers}, n


def memit(model, tok, facts, which, C, lam, Z):
    """apply the MEMIT update in place (model fp32); Z [N, d] targets at the last layer; returns per-layer stats"""
    z = LAYERS[-1]
    subj = [f["subject"] for f in facts]
    stats = []
    for li, l in enumerate(LAYERS):
        texts = [p + f["rewrite"] for f in facts for p in PREFIXES]
        _, K = at_subject(model, tok, texts, [f["subject"] for f in facts for _ in PREFIXES], z, [l])
        Kl = K[l].view(len(facts), len(PREFIXES), -1).mean(1).double()              # [N, d_in]
        cur, _ = at_subject(model, tok, [f["rewrite"] for f in facts], subj, z, [])
        R = (Z.double() - cur.double()) / (len(LAYERS) - li)                       # [N, d]
        Amat = lam * C[l] + Kl.t() @ Kl                                            # [d_in, d_in]
        X = torch.linalg.solve(Amat, Kl.t())                                       # [d_in, N]
        dW = R.t() @ X.t()                                                         # [d, d_in]
        W = model.model.layers[l].mlp.down_proj.weight
        with torch.no_grad():
            W += dW.to(W.dtype)
        stats.append({"layer": l, "dW_rel": float(dW.norm() / W.double().norm()), "resid_norm": float(R.norm(dim=1).mean())})
    return stats
