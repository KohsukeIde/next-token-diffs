"""Write a constant token bias into the unembedding matrix, in closed form (2026-12-03, line S2-rotation-diff).

A bias b on the logits (fit_bias.py; the cut of bias_trunc.py) is context-free: softmax(z(x) + b). bias_write.py
moves it through one direction of the residual stream and reaches 38% of it at the 2B, because one direction cannot
set a different value for every token. Here the bias goes where it lives: row v of the unembedding W gets
    W[v] += b[v] * m,
with ONE vector m chosen so that m @ y(x) is as close to 1 as possible on text, y(x) being the state the unembedding
reads (after the final norm): the ridge regression of the constant 1 on y, m = (sum y y^T + lam * tr / d * I)^-1 sum y.
The logit of token v then moves by b[v] * (m @ y(x)), i.e. by b[v] times a factor near 1 that is the same for every
token at a position. No gradient step; forward passes and one d x d solve; a rank-1 change of one matrix.

Tied models (Qwen3.5-2B / 4B store one matrix for input and output): --tie untie writes the changed output matrix as
its own tensor (lm_head.weight) and sets tie_word_embeddings false, so the input side is untouched; --tie keep
changes the shared matrix in place (the input embedding of token v also moves by b[v] * m; only the tokens of the
bias file move). Models that already store an output matrix (9B / 27B) take --tie untie.

    python bias_head.py --rec DIR --bias-json bias_top1024.json --file DIFF_DIR --out DIR --tie untie|keep
        [--alpha 1.0] [--lam 1e-4] [--max-tokens 200000] [--skip-first 16] [--max-tok 8192] [--held-every 5]
Writes DIR/ckpt (every other tensor byte-identical to --rec, checked) and DIR/bias_head.json with, on held-out
positions: the mean and spread of m @ y(x); KL(softmax(z + alpha b) || .) for the unchanged model and for the written
checkpoint RELOADED from disk (so a loader that ignores the new tensor would show). Refuses to overwrite.
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np


def constant_readout(C, mu, lam):
    """m minimising sum_x (m @ y(x) - 1)^2 + lam * tr(C) / d * |m|^2, from C = sum y y^T and mu = sum y (float64)."""
    C = np.asarray(C, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    d = len(mu)
    assert C.shape == (d, d) and np.isfinite(C).all() and np.isfinite(mu).all() and lam >= 0
    tr = np.trace(C)
    assert tr > 0
    m = np.linalg.solve(C + lam * tr / d * np.eye(d), mu)
    assert np.isfinite(m).all()
    return m


def read_bias(path, vocab, alpha):
    """Token ids (sorted) and alpha-scaled values of a logit-bias file ({"logit_bias": {id: value}})."""
    raw = json.load(open(path))
    assert set(raw) == {'logit_bias'} and raw['logit_bias'], path
    ids = np.array(sorted(int(k) for k in raw['logit_bias']), dtype=np.int64)
    vals = np.array([float(raw['logit_bias'][str(i)]) for i in ids], dtype=np.float64) * alpha
    assert len(set(ids.tolist())) == len(ids) and ids.min() >= 0 and ids.max() < vocab and np.isfinite(vals).all()
    return ids, vals


def head_delta(vals, m):
    """Rows added to the unembedding for the bias tokens: outer(b, m)."""
    return np.outer(vals, m)


def factor_stats(t):
    t = np.asarray(t, dtype=np.float64)
    return dict(mean=float(t.mean()), std=float(t.std()), min=float(t.min()), max=float(t.max()),
                p01=float(np.quantile(t, 0.01)), p99=float(np.quantile(t, 0.99)), positions=int(len(t)))


def untie_config(cfg):
    """Clear the stored tying flags, including nested text configurations."""
    cfg['tie_word_embeddings'] = False
    if 'tie_word_embeddings' in cfg.get('text_config', {}):
        cfg['text_config']['tie_word_embeddings'] = False


def run(a):
    if a.alpha == 0:
        raise SystemExit("--alpha must be nonzero")
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from common import load_hf, batches, collate
    from rdiff_write import read_sequences, selected_sequences
    from rot_xcommon import checkpoint_files, checkpoint_hash
    from stamp_file import sha256

    t0 = time.monotonic()
    assert torch.cuda.is_available(), 'CUDA required'
    assert a.tie in ('untie', 'keep') and a.held_every >= 2 and a.max_tokens > 0 and a.skip_first >= 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_path, ckpt = out / 'bias_head.json', out / 'ckpt'
    assert not res_path.exists() and not ckpt.exists(), 'result already exists'
    rec = Path(a.rec).resolve()
    model = load_hf(str(rec), torch.bfloat16)
    head = model.lm_head
    # 2026-12-07 (agy R1-1): whether the output matrix is the input embedding is read from the model itself; a config
    # can carry the flag at the top level, under text_config, or only as the library's default
    tied = head.weight is model.get_input_embeddings().weight
    assert type(tied) is bool
    assert isinstance(head, torch.nn.Linear) and head.bias is None
    V, d = head.weight.shape
    if tied:
        assert head.weight is model.model.embed_tokens.weight
    else:
        assert a.tie == 'untie', 'this checkpoint stores its own output matrix: use --tie untie'
    ids, vals = read_bias(a.bias_json, V, a.alpha)
    b = torch.zeros(V, dtype=torch.float64, device='cuda')
    b[torch.as_tensor(ids, device='cuda')] = torch.as_tensor(vals, device='cuda')
    seqs = read_sequences(a.file, V)
    indices, offsets = selected_sequences(seqs, a.max_tokens)
    limits = {int(i): int(offsets[j + 1] - offsets[j]) for j, i in enumerate(indices)}
    fit = [int(i) for i in indices if i % a.held_every != 0 and limits[int(i)] > a.skip_first]
    held = [int(i) for i in indices if i % a.held_every == 0 and limits[int(i)] > a.skip_first]
    assert fit and held

    def states(mdl, which):
        """The states the unembedding reads, at the selected positions, batch by batch (bf16 on the GPU)."""
        sub = [seqs[i] for i in which]
        for idx in batches(sub, a.max_tok, 0, shuffle=False):
            tok, att, _, _ = collate(sub, idx)
            bi, pi = [], []
            for j, k in enumerate(idx):
                pos = list(range(a.skip_first, limits[which[k]]))
                bi.extend([j] * len(pos))
                pi.extend(pos)
            bi = torch.tensor(bi, device='cuda')
            pi = torch.tensor(pi, device='cuda')
            yield mdl.model(input_ids=tok, attention_mask=att, use_cache=False).last_hidden_state[bi, pi]

    with torch.no_grad():
        C = torch.zeros(d, d, dtype=torch.float64, device='cuda')
        mu = torch.zeros(d, dtype=torch.float64, device='cuda')
        n = 0
        for y in states(model, fit):
            y = y.double()
            C.addmm_(y.T, y)
            mu += y.sum(0)
            n += len(y)
        m = constant_readout(C.cpu().numpy(), mu.cpu().numpy(), a.lam)
        mt = torch.as_tensor(m, device='cuda')
        W0 = head.weight.detach().clone()
        chunk = 128
        # unchanged model on held-out positions: the target's distance, the factor m @ y, and the cached states
        cache, factor, k_orig, k_ideal, nh = [], [], 0., 0., 0
        for y in states(model, held):
            cache.append(y.cpu())
            t = y.double() @ mt
            factor.append(t.cpu())
            for j in range(0, len(y), chunk):
                z = (y[j:j + chunk] @ W0.T).float().double()
                target = (z + b).log_softmax(-1)
                k_orig += float((target.exp() * (target - z.log_softmax(-1))).sum())
                zi = z + b[None, :] * t[j:j + chunk, None]          # the logits the written head gives, in exact arithmetic
                k_ideal += float((target.exp() * (target - zi.log_softmax(-1))).sum())
            nh += len(y)
        factor = torch.cat(factor).numpy()
        # the change of the weights
        delta = torch.as_tensor(head_delta(vals, m), device='cuda')                      # [tokens, d] float64
        rows = torch.as_tensor(ids, device='cuda')
        new_rows = (W0[rows].double() + delta).to(W0.dtype)
        realised = float((new_rows.double() - W0[rows].double() - delta).norm() / delta.norm())   # rounding to the stored dtype
        if tied and a.tie == 'untie':
            head.weight = torch.nn.Parameter(W0.clone(), requires_grad=False)
            model.config.tie_word_embeddings = False
            if hasattr(model.config, 'text_config') and hasattr(model.config.text_config, 'tie_word_embeddings'):
                model.config.text_config.tie_word_embeddings = False
            assert head.weight is not model.model.embed_tokens.weight
        head.weight[rows] = new_rows
        Wn = head.weight.detach()

    # write the checkpoint shard by shard: every stored tensor is copied as it is, except the edited matrix
    index, shards = checkpoint_files(rec)
    ckpt.mkdir()
    emb_keys = []
    stored_head = None
    for shard in shards:
        with safe_open(str(shard), framework='pt', device='cpu') as f:
            for key in f.keys():
                if key.endswith('embed_tokens.weight'):
                    emb_keys.append((shard.name, key))
                if key == 'lm_head.weight':
                    stored_head = shard.name
    assert len(emb_keys) == 1, emb_keys
    assert (stored_head is None) == tied, 'stored output matrix and tie_word_embeddings disagree'
    if a.tie == 'keep':
        target_shard, target_key = emb_keys[0]
    else:
        target_shard, target_key = (stored_head or shards[-1].name), 'lm_head.weight'
    for shard in shards:
        tensors = {}
        with safe_open(str(shard), framework='pt', device='cpu') as f:
            meta = f.metadata()
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        if shard.name == target_shard:
            if target_key in tensors:
                before = tensors[target_key]
                assert before.shape == (V, d) and torch.equal(before.to(W0.dtype), W0.cpu()), 'stored matrix differs from the loaded one'
                new = before.clone()
                new[torch.as_tensor(ids)] = new_rows.cpu().to(before.dtype)
                tensors[target_key] = new
            else:
                tensors[target_key] = Wn.cpu().contiguous()
        save_file(tensors, str(ckpt / shard.name), metadata=meta or {'format': 'pt'})
        del tensors
    for path in rec.iterdir():
        if path.is_file() and not path.name.endswith('.safetensors'):
            shutil.copyfile(path, ckpt / path.name)
    if a.tie == 'untie' and tied:
        cfg = json.load(open(ckpt / 'config.json'))
        untie_config(cfg)
        json.dump(cfg, open(ckpt / 'config.json', 'w'), indent=2)
        if index is not None:
            ix = json.load(open(ckpt / index.name))
            ix['weight_map']['lm_head.weight'] = target_shard
            json.dump(ix, open(ckpt / index.name, 'w'), indent=2)
    # every other stored tensor is byte-identical (the runs of 2026-12-03 checked value equality with torch.equal)
    checked = 0
    for shard in shards:
        with safe_open(str(shard), framework='pt', device='cpu') as f0, safe_open(str(ckpt / shard.name), framework='pt', device='cpu') as f1:
            k0, k1 = set(f0.keys()), set(f1.keys())
            extra = {target_key} if shard.name == target_shard else set()
            assert k1 - k0 <= extra and k0 <= k1, (shard.name, k1 ^ k0)
            for key in k0:
                if key == target_key and shard.name == target_shard:
                    continue
                x0, x1 = f0.get_tensor(key), f1.get_tensor(key)
                # bytes, not values: torch.equal alone would accept +0.0 against -0.0 (Codex review, 2026-12-04)
                assert x0.dtype == x1.dtype and x0.shape == x1.shape, key
                assert torch.equal(x0.contiguous().view(torch.uint8), x1.contiguous().view(torch.uint8)), key
                checked += 1
    # reload from disk and measure
    del model
    torch.cuda.empty_cache()
    new_model = load_hf(str(ckpt), torch.bfloat16)
    assert new_model.config.tie_word_embeddings is (tied and a.tie == 'keep')
    with torch.no_grad():
        Wl = new_model.lm_head.weight.detach()
        assert torch.equal(Wl[rows], new_rows), 'the reloaded output matrix does not hold the written rows'
        k_new, k_new_orig, nn_, ci, state_diff = 0., 0., 0, 0, 0.
        for y in states(new_model, held):
            y0 = cache[ci].cuda()
            ci += 1
            assert y.shape == y0.shape
            rel = float((y.double() - y0.double()).norm() / y0.double().norm())
            state_diff = max(state_diff, rel)
            if a.tie == 'untie':            # only the output matrix was written: the states are the same up to kernel noise
                assert rel < 1e-2, f'the states changed although only the output matrix was written: {rel}'
            for j in range(0, len(y), chunk):
                z0 = (y0[j:j + chunk] @ W0.T).float().double()
                zn = (y[j:j + chunk] @ Wl.T).float().double()
                target = (z0 + b).log_softmax(-1)
                ln, lo = zn.log_softmax(-1), z0.log_softmax(-1)
                k_new += float((target.exp() * (target - ln)).sum())
                k_new_orig += float((ln.exp() * (ln - lo)).sum())
            nn_ += len(y)
        assert nn_ == nh and ci == len(cache)
    result = dict(args=vars(a), sha256=dict(rec=checkpoint_hash(str(rec)), bias=sha256(a.bias_json), built=checkpoint_hash(str(ckpt))),
                  tied_before=tied, tie=a.tie, vocab=int(V), width=int(d), bias_tokens=int(len(ids)),
                  fit=dict(sequences=len(fit), positions=int(n)), constant=factor_stats(factor),
                  held=dict(sequences=len(held), positions=int(nh), kl_target_orig=k_orig / nh, kl_target_exact=k_ideal / nh,
                            kl_target_new=k_new / nh, reduction=1 - k_new / k_orig, kl_new_orig=k_new_orig / nh,
                            states_max_relative_change=state_diff),
                  saved=dict(target_shard=target_shard, target_key=target_key, untouched_tensors_checked=checked,
                             rounding_relative=realised, m_norm=float(np.linalg.norm(m)),
                             delta_fro=float(delta.norm()), row_norm_mean=float(W0[rows].double().norm(dim=1).mean())),
                  seconds=time.monotonic() - t0)
    with open(res_path, 'x') as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: result[k] for k in ('constant', 'held', 'saved')}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('rec', 'bias-json', 'file', 'out', 'tie'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--lam', type=float, default=1e-4)
    p.add_argument('--max-tokens', type=int, default=200000)
    p.add_argument('--skip-first', type=int, default=16)
    p.add_argument('--max-tok', type=int, default=8192)
    p.add_argument('--held-every', type=int, default=5)
    run(p.parse_args())


if __name__ == '__main__':
    main()
