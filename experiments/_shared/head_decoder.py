"""Recipient-side least-squares head decoder; no backpropagation.

H contains post-final-norm states. R is alpha*d~ on U and exactly zero elsewhere.
No centering or softmax gauge removal is performed: a shift on U alone is NOT a
vocabulary-wide constant. A dense per-position constant is softmax-invariant,
but is still fitted by this logit-space objective if supplied in R.
C=HH^T/N gives uniform shrinkage 1/(1+lam/N), not isotropic ridge. Null directions
use the minimum-norm pseudoinverse (the covariance penalty cannot remove them).
"""
import argparse
import json
import math
import os



def untie_head(model, trainable=False):
    """Copy the existing output weight; leave the input embedding untouched."""
    import torch
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone(), requires_grad=trainable)
    model.config.tie_word_embeddings = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.tie_word_embeddings = False


def finish_untied_export(out):
    """save_student copies init metadata: fix ties and regenerate its weight index."""
    from safetensors import safe_open
    path = os.path.join(out, "config.json")
    with open(path) as f:
        config = json.load(f)
    config["tie_word_embeddings"] = False
    if isinstance(config.get("text_config"), dict):
        config["text_config"]["tie_word_embeddings"] = False
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    with safe_open(os.path.join(out, "model.safetensors"), framework="pt") as f:
        weight_map = {k: "model.safetensors" for k in f.keys()}
    assert "lm_head.weight" in weight_map, "untied head missing from checkpoint"
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)


def accumulate_sparse(rhs, gram, h, ids, r):
    """CPU accumulators: [V,d] fp32, [d,d] fp64; never materialize dense R."""
    h = h.to(device=rhs.device, dtype=rhs.dtype)
    hd = h.double()
    gram.addmm_(hd.t(), hd)
    for slot in range(ids.shape[1]):
        valid = ids[:, slot] >= 0
        rhs.index_add_(0, ids[valid, slot].long(), r[valid, slot, None].to(h.dtype) * h[valid])


def solve_head(rhs, gram, n, lam, block=4096):
    """Overwrite RH^T by dW in bounded vocabulary blocks; return dW and rank."""
    import torch
    if n <= 0 or not math.isfinite(lam) or lam < 0:
        raise ValueError("need training positions and finite nonnegative lam")
    values, vectors = torch.linalg.eigh(gram.double())
    tol = values.abs().max() * gram.shape[0] * torch.finfo(torch.float64).eps
    keep = values > tol
    inv = torch.zeros_like(values)
    inv[keep] = 1 / (values[keep] * (1 + lam / n))
    inverse = (vectors * inv) @ vectors.t()
    for lo in range(0, rhs.shape[0], block):
        rhs[lo:lo + block] = (rhs[lo:lo + block].double() @ inverse).to(rhs.dtype)
    return rhs, int(keep.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", required=True)
    p.add_argument("--files", required=True)
    p.add_argument("--alphas", default="1")
    p.add_argument("--tail", type=int, choices=[0, 1], default=0)
    p.add_argument("--lam", type=float, required=True)
    p.add_argument("--max-positions", type=int, default=0, help="training cap; 0 = all, deterministic batch order")
    p.add_argument("--held-every", type=int, default=50)
    p.add_argument("--mb-tok", type=int, default=8192)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--guard", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if not math.isfinite(a.lam) or a.lam < 0 or a.max_positions < 0 or a.held_every < 0:
        p.error("lam, max-positions and held-every must be nonnegative (lam finite)")
    if a.chunk <= 0 or a.mb_tok <= 0:
        p.error("chunk and mb-tok must be positive")
    from consume import ROOT, arm_guard, mapped_under_root, sha256, tokenizer_digest
    files = [f if os.path.isabs(f) else f"{ROOT}/{f}" for f in a.files.split("+")]
    alphas = [float(x) for x in a.alphas.split("+")]
    if len(files) != len(alphas) or not all(math.isfinite(x) for x in alphas):
        p.error("need one finite alpha per file")
    # This tool generates an index after save_student, including for a
    # monolithic input that has no index to trigger the ordinary copy guard.
    from common import refuse_export_alias
    refuse_export_alias(a.init, os.path.join(a.out, "ckpt"), writes_index=True)
    os.makedirs(a.out, exist_ok=True)
    opened = set()
    allowed = [os.path.realpath(x) for x in [a.init, a.out, f"{ROOT}/code", f"{ROOT}/venv", f"{ROOT}/hf_home"] + files]
    if a.guard:
        arm_guard(allowed, opened)
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from common import batches, collate, hidden, load_hf, save_student
    assert torch.cuda.is_available(), "CUDA not available"
    # fp32 means full fp32, not TF32, for residual readouts.
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(a.init)
    digest = tokenizer_digest(tok)
    seqs, rows, parts, checks = [], [], [], []
    for fi, folder in enumerate(files):
        with open(os.path.join(folder, "meta.json")) as f:
            art = json.load(f)["artifact"]
        got = {key + "_sha256": sha256(os.path.join(folder, name))
               for key, name in (("seqs", "seqs.jsonl"), ("labels", "labels.npz"))}
        assert all(art[k] == v for k, v in got.items()), (folder, "artifact hash mismatch")
        assert art["tokenizer_sha256"] == digest, (folder, "tokenizer mismatch")
        checks.append({"file": folder, **got, "tokenizer_sha256": digest, "alpha": alphas[fi]})
        with np.load(os.path.join(folder, "labels.npz")) as z:
            ids = z["ids"]
            delta = z["lp_e"].astype(np.float32) - z["lp_b"].astype(np.float32)
            if a.tail:
                assert "ctail" in z.files, f"{folder} has no ctail"
                delta -= z["ctail"].astype(np.float32)[:, None]
            delta[ids < 0] = 0
            assert np.isfinite(delta).all(), "nonfinite delta"
            parts.append((ids, delta * alphas[fi]))
            off = z["offset"]
        with open(os.path.join(folder, "seqs.jsonl")) as f:
            records = [json.loads(line) for line in f]
        assert len(off) == len(records) + 1 and off[0] == 0 and off[-1] == len(ids)
        for i, record in enumerate(records):
            assert 1 <= record["start"] < len(record["ids"])
            assert off[i + 1] - off[i] == len(record["ids"]) - record["start"]
            seqs.append((record["ids"], record["start"], record["id"]))
            rows.append((fi, int(off[i]), int(off[i + 1])))
    assert parts and all(ids.shape[1] == parts[0][0].shape[1] for ids, _ in parts), "files differ in stored width"
    held = set(range(0, len(seqs), a.held_every)) if a.held_every else set()
    train = [i for i in range(len(seqs)) if i not in held]
    model = load_hf(a.init, torch.bfloat16)
    w0 = model.lm_head.weight.detach()
    vocab, dim = w0.shape
    assert all(int(ids.max()) < vocab for ids, _ in parts), "token ids exceed vocabulary"

    def check_maps():
        maps = mapped_under_root()
        assert all(any(m.startswith(x + "/") for x in allowed) for m in maps), maps
        return maps

    maps0 = check_maps()

    def positions(indices, limit=0):
        subset = [seqs[i] for i in indices]
        used = 0
        for batch in batches(subset, a.mb_tok, 0, shuffle=False):
            inputs, att, mask, _ = collate(subset, batch)
            h = hidden(model, inputs, att)[mask]
            lids, changes = [], []
            for j in batch:
                fi, lo, hi = rows[indices[j]]
                lids.append(parts[fi][0][lo:hi])
                changes.append(parts[fi][1][lo:hi])
            ids = torch.from_numpy(np.concatenate(lids)).long()
            r = torch.from_numpy(np.concatenate(changes))
            size = min(len(h), limit - used) if limit else len(h)
            for lo in range(0, size, a.chunk):
                hi = min(size, lo + a.chunk)
                yield h[lo:hi], ids[lo:hi], r[lo:hi]
            used += size
            if limit and used >= limit:
                return

    with torch.no_grad():
        rhs = torch.zeros(vocab, dim, dtype=torch.float32)
        gram = torch.zeros(dim, dim, dtype=torch.float64)
        n = 0
        for h, ids, r in positions(train, a.max_positions):
            accumulate_sparse(rhs, gram, h.cpu(), ids, r)
            n += len(h)
        print(f"solving {n} positions, RHS {rhs.numel() * 4} bytes", flush=True)
        dw, rank = solve_head(rhs, gram, n, a.lam)
        norm = math.sqrt(sum(float(x.double().square().sum()) for x in dw.split(4096)))
        dw = dw.cuda()
        untie_head(model)
        for lo in range(0, vocab, 4096):
            model.lm_head.weight[lo:lo + 4096].copy_(w0[lo:lo + 4096].float() + dw[lo:lo + 4096])

        def fit(indices, limit=0):
            count, before, after, err2, r2 = 0, 0., 0., 0., 0.
            for h, ids, r in positions(indices, limit):
                ids, r = ids.cuda(), r.cuda()
                zi = (h @ w0.t()).float()
                target = zi.scatter_add(1, ids.clamp_min(0), r).log_softmax(-1)
                lp = (h @ model.lm_head.weight.t()).float().log_softmax(-1)
                q = target.exp()
                before += float((q * (target - zi.log_softmax(-1))).sum())
                after += float((q * (target - lp)).sum())
                residual = h.float() @ dw.t()
                residual.scatter_add_(1, ids.clamp_min(0), -r)
                err2 += float(residual.double().square().sum())
                r2 += float(r.double().square().sum())
                count += len(h)
            return {"positions": count, "kl_q_init": before / count if count else None,
                    "kl_q_student": after / count if count else None,
                    "relative_logit_residual": math.sqrt(err2 / r2) if r2 else (0. if count and err2 == 0 else None),
                    "residual_squared": err2, "target_squared": r2}

        report = {"args": vars(a), "files": checks, "positions_used": n, "lam": a.lam,
                  "shrinkage": 1 / (1 + a.lam / n), "gram_rank": rank, "dw_norm": norm,
                  "train_fit": fit(train, a.max_positions), "held_fit": fit(sorted(held)),
                  "residual_definition": "fp32 dW H - R before bf16 weight rounding; KL uses deployed bf16 head"}
        # Full sequence contexts, but compare only a few recorded positions.
        probes = []
        for i in (sorted(held) or train)[:3]:
            inputs, att, mask, _ = collate(seqs, [i])
            expected = (hidden(model, inputs, att)[mask][:2] @ model.lm_head.weight.t()).cpu()
            probes.append((inputs.cpu(), att.cpu(), mask.cpu(), expected))
        ckpt = os.path.join(a.out, "ckpt")
        save_student(model, a.init, ckpt)
        finish_untied_export(ckpt)
        del model, w0, dw, rhs
        torch.cuda.empty_cache()
        reloaded = load_hf(ckpt, torch.bfloat16)
        assert not reloaded.config.tie_word_embeddings, "checkpoint retied output head"
        assert reloaded.lm_head.weight.data_ptr() != reloaded.get_input_embeddings().weight.data_ptr()
        maxdiff = 0.
        for inputs, att, mask, expected in probes:
            got = hidden(reloaded, inputs.cuda(), att.cuda())[mask.cuda()][:2] @ reloaded.lm_head.weight.t()
            diff = float((got.float().cpu() - expected.float()).abs().max())
            assert math.isfinite(diff) and diff < 1e-2, f"checkpoint logit mismatch: {diff} >= 1e-2"
            maxdiff = max(maxdiff, diff)
        report["reload_check"] = {"max_abs_diff": maxdiff, "sequences": len(probes), "held_out": bool(held)}
    report["opened_under_root"] = sorted(opened)
    report["mapped_under_root"] = sorted(maps0 | check_maps())
    with open(os.path.join(a.out, "head_decoder.json"), "w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
