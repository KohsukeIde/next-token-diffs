"""Write a constant logit bias through the last MLP with two closed-form solves.

Only selected text positions (including prompt and final positions, as in
rdiff_apply) contribute. The token budget precedes skip-first and the split.
HELD caches contain CPU hidden states, never full-vocabulary distributions.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np


def readout_fit(W, q, b, rho, chunk=2048):
    """Weighted, gauge-invariant float64 ridge; torch tensors on one device."""
    import torch
    assert W.ndim == 2 and q.shape == b.shape == (len(W),)
    assert chunk > 0 and np.isfinite(rho) and rho >= 0
    q, b = q.double(), b.double()
    assert torch.isfinite(q).all() and torch.isfinite(b).all()
    assert (q >= 0).all() and abs(float(q.sum()) - 1) < 1e-6
    q = q / q.sum()
    d = W.shape[1]
    M = torch.zeros(d, d, dtype=torch.float64, device=W.device)
    m = torch.zeros(d, dtype=torch.float64, device=W.device)
    rhs = torch.zeros_like(m)
    mean = q @ b
    for i in range(0, len(W), chunk):
        x, p = W[i:i+chunk].double(), q[i:i+chunk]
        assert torch.isfinite(x).all()
        M.addmm_(x.T, p[:, None] * x)
        m += x.T @ p
        rhs += x.T @ (p * (b[i:i+chunk] - mean))
    M -= torch.outer(m, m)
    ridge = rho * M.trace() / d
    assert float(M.trace()) > 0
    M.diagonal().add_(ridge)
    c = torch.linalg.solve(M, rhs)
    assert torch.isfinite(c).all()
    a0 = mean - m @ c
    error = torch.zeros((), dtype=torch.float64, device=W.device)
    for i in range(0, len(W), chunk):
        res = W[i:i+chunk].double() @ c + a0 - b[i:i+chunk]
        error += q[i:i+chunk] @ res.square()
    total = q @ (b - mean).square()
    assert float(total) > 0, 'constant bias: weighted R2 undefined'
    return c, dict(r2=1-float(error/total), a0=float(a0), ridge=float(ridge),
                   weighted_sse=float(error), weighted_sst=float(total))


def coefficient_fit(A, r, lam):
    """Uncentred float64 ridge from streamed sufficient statistics."""
    import torch
    assert A.ndim == 2 and A.shape == (len(r), len(r)) and r.ndim == 1
    assert np.isfinite(lam) and lam >= 0
    assert torch.isfinite(A).all() and torch.isfinite(r).all()
    A, r = A.double().clone(), r.double()
    assert float(A.trace()) > 0
    ridge = lam * A.trace() / len(r)
    A.diagonal().add_(ridge)
    w = torch.linalg.solve(A, r)
    assert torch.isfinite(w).all()
    return w, float(ridge)


def coefficient_metrics(s, prediction):
    import torch
    s, prediction = s.double(), prediction.double()
    assert s.ndim == 1 and s.shape == prediction.shape and len(s) > 1
    assert torch.isfinite(s).all() and torch.isfinite(prediction).all()
    sx, px = s-s.mean(), prediction-prediction.mean()
    denom = sx.norm() * px.norm()
    assert float(s.square().sum()) > 0 and float(denom) > 0, 'undefined coefficient diagnostic'
    return dict(r2_uncentred=1-float((s-prediction).square().sum()/s.square().sum()),
                correlation=float(sx @ px / denom))


def norm_check(norm, h, head):
    """Test the actual module in float32, without changing the loaded model, and read its gain from it.

    2026-12-03: the Qwen3.5 final norm is x / rms(x) * (1 + weight) (weight initialised at 0), Qwen2.5's is
    x / rms(x) * weight. The gain is therefore measured from the module (least squares per dimension of its output on
    x / rms(x)) and must then equal one of the two conventions and reproduce the module within 1e-3."""
    import torch
    assert isinstance(head, torch.nn.Linear) and head.bias is None, 'lm_head must be linear without bias'
    assert norm.weight.ndim == 1 and norm.weight.shape == h.shape[-1:]
    # These are explicit HF RMSNorm epsilon attribute names, not inferred defaults.
    names = [name for name in ('variance_epsilon', 'eps') if hasattr(norm, name)]
    assert names, 'final norm must expose its epsilon'
    eps = float(getattr(norm, names[0]))
    assert all(float(getattr(norm, name)) == eps for name in names)
    assert np.isfinite(eps) and eps > 0
    x = h.float()
    assert x.ndim == 2 and len(x) >= 8, 'the norm check needs several positions'
    unit = x / (x.square().mean(-1, keepdim=True) + eps).sqrt()
    actual = copy.deepcopy(norm).float()(x)
    assert torch.isfinite(actual).all()
    g = (actual * unit).sum(0) / unit.square().sum(0)
    assert torch.isfinite(g).all() and (g.abs() >= 1e-6).all(), 'zero/invalid norm gain'
    rel = float((actual - g * unit).norm() / actual.norm())
    assert rel <= 1e-3, f'final norm is not g*h/rms(h): relative error {rel}'
    w = norm.weight.detach().float()
    conventions = {'weight': w, 'one_plus_weight': 1 + w}
    errors = {k: float((g - v).norm() / g.norm()) for k, v in conventions.items()}
    convention = min(errors, key=errors.get)
    assert errors[convention] <= 1e-3, f'measured gain matches neither convention: {errors}'
    return g.double(), eps, dict(relative_error=rel, tolerance=1e-3, eps=eps, gain_convention=convention,
                               gain_convention_error=errors[convention],
                               min_abs_gain=float(g.abs().min()), lm_head_bias=False)


def log_probs(z):
    # Logits originate in float32; double normalization avoids cancellation in
    # small held-out KLs and double summation preserves corpus-level accuracy.
    return z.double().log_softmax(-1)


def kl_sum(target, other):
    return float((target.exp() * (target-other)).sum())


def write_results(out, *, args, sha256, norm_check, readout, fit, held,
                  lambdas, top_tokens, best_lambda, build, seconds):
    """Exclusive JSON writer; job manifests/logs may already be in out."""
    result = dict(args=args, sha256=sha256, norm_check=norm_check, readout=readout,
                  fit=fit, held=held, lambdas=lambdas, top_tokens=top_tokens,
                  best_lambda=best_lambda, build=build, seconds=seconds)
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'bias_write.json').open('x') as f:
        f.write(payload + '\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('rec', 'bias', 'file', 'out'):
        p.add_argument('--'+key, required=True)
    p.add_argument('--alpha', type=float, default=1.)
    p.add_argument('--rho', type=float, default=1e-3)
    p.add_argument('--lambdas', default='1e-3+1e-2+1e-1')
    p.add_argument('--max-tokens', type=int, default=200000)
    p.add_argument('--skip-first', type=int, default=16)
    p.add_argument('--max-tok', type=int, default=8192)
    p.add_argument('--held-every', type=int, default=5)
    p.add_argument('--build')
    args = p.parse_args()
    import torch
    with torch.no_grad():
        run(args)


def run(args):
    import torch
    from transformers import AutoTokenizer
    from common import load_hf, batches, collate
    from rdiff_write import read_sequences, selected_sequences
    from rot_xcommon import checkpoint_hash
    from stamp_file import sha256
    from bias_trunc import importance, gauge

    start = time.monotonic()
    assert torch.cuda.is_available(), 'CUDA required'
    assert args.max_tokens > 0 and args.max_tok > 0 and args.skip_first >= 0 and args.held_every >= 2
    assert np.isfinite(args.alpha) and np.isfinite(args.rho) and args.rho >= 0
    lambdas = [float(x) for x in args.lambdas.split('+')]
    assert lambdas and len(set(lambdas)) == len(lambdas)
    assert all(np.isfinite(x) and x >= 0 for x in lambdas)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    assert not (out/'bias_write.json').exists(), 'result already exists'
    if args.build:
        assert Path(args.build).name == args.build and args.build not in ('.', '..')
        assert not (out/args.build).exists(), 'build destination already exists'
    hashes = dict(rec=checkpoint_hash(args.rec), bias=sha256(args.bias),
                  seqs=sha256(str(Path(args.file)/'seqs.jsonl')))
    model = load_hf(args.rec, torch.bfloat16)
    W = model.lm_head.weight
    V, d = W.shape
    bias = np.load(args.bias, allow_pickle=False)
    assert bias.shape == (V,) and np.issubdtype(bias.dtype, np.floating) and np.isfinite(bias).all()
    b = torch.as_tensor(args.alpha * bias.astype(np.float64), device=W.device)
    assert torch.isfinite(b).all()
    seqs = read_sequences(args.file, V)
    indices, offsets = selected_sequences(seqs, args.max_tokens)
    limits = {int(i): int(offsets[j+1]-offsets[j]) for j, i in enumerate(indices)}
    fit = [int(i) for i in indices if i % args.held_every != 0 and limits[int(i)] > args.skip_first]
    held = [int(i) for i in indices if i % args.held_every == 0 and limits[int(i)] > args.skip_first]
    assert fit and held, 'both splits need selected positions'
    layer = model.model.layers[-1]
    down = layer.mlp.down_proj
    assert isinstance(down, torch.nn.Linear) and down.weight.ndim == 2 and down.weight.shape[0] == d
    original = down.weight.detach().clone()
    width = original.shape[1]
    chunk = 128  # bound full-vocabulary distributions even for 248k-token heads
    checked = None

    def stream(which, capture):
        nonlocal checked
        sub = [seqs[i] for i in which]
        for idx in batches(sub, args.max_tok, 0, shuffle=False):
            ids, att, _, _ = collate(sub, idx)
            bi, pi = [], []
            for j, k in enumerate(idx):
                pos = list(range(args.skip_first, limits[which[k]]))
                bi.extend([j]*len(pos)); pi.extend(pos)
            bi = torch.tensor(bi, device=W.device, dtype=torch.long)
            pi = torch.tensor(pi, device=W.device, dtype=torch.long)
            box = {}
            def raw_hook(m, inputs, output):
                assert 'raw' not in box
                box['raw'] = (output[0] if isinstance(output, tuple) else output)[bi, pi]
            def act_hook(m, inputs):
                assert 'acts' not in box
                box['acts'] = inputs[0][bi, pi]
            handles = [layer.register_forward_hook(raw_hook)]
            if capture:
                handles.append(down.register_forward_pre_hook(act_hook))
            try:
                h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[bi, pi]
            finally:
                for handle in handles:
                    handle.remove()
            assert 'raw' in box and (not capture or 'acts' in box)
            if checked is None:
                checked = norm_check(model.model.norm, box['raw'], model.lm_head)
                # Ensure the captured block output really feeds the final norm.
                assert torch.equal(model.model.norm(box['raw']), h), 'extra processing after last block/norm'
            s = (box['raw'].double().square().mean(-1) + checked[1]).sqrt()
            assert h.shape == (len(pi), d) and torch.isfinite(h).all() and torch.isfinite(s).all()
            yield tuple(which[k] for k in idx), h, box.get('acts'), s

    A = torch.zeros(width, width, device=W.device, dtype=torch.float64)
    r = torch.zeros(width, device=W.device, dtype=torch.float64)
    q = torch.zeros(V, device=W.device, dtype=torch.float64)
    n, ss, ss2 = 0, 0., 0.
    for _, h, acts, s in stream(fit, True):
        assert acts.shape == (len(s), width) and torch.isfinite(acts).all()
        for j in range(0, len(s), chunk):
            x = acts[j:j+chunk].double()
            A.addmm_(x.T, x)
            r += x.T @ s[j:j+chunk]
            z = model.lm_head(h[j:j+chunk]).float()
            assert torch.isfinite(z).all()
            q += z.softmax(-1).sum(0, dtype=torch.float64)
        n += len(s); ss += float(s.sum()); ss2 += float(s.square().sum())
    assert n > 1
    q /= n
    c, readout = readout_fit(W, q, b, args.rho)
    u = c / checked[0]
    solutions = [coefficient_fit(A, r, lam) for lam in lambdas]
    del A, r
    shift = torch.cat([W[j:j+2048].double() @ c for j in range(0, V, 2048)])
    qnp, bnp = q.cpu().numpy(), b.cpu().numpy()
    imp = importance(bnp, qnp)
    assert np.isfinite(imp).all()
    top = np.argsort(-imp, kind='stable')[:min(20, V)]
    tok = AutoTokenizer.from_pretrained(args.rec, local_files_only=True)
    top_tokens = [dict(id=int(i), token=tok.decode([int(i)]), importance=float(imp[i]),
                       target_shift=float(bnp[i]-gauge(bnp, qnp))) for i in top]
    top_gpu = torch.as_tensor(top.copy(), device=W.device)
    cache, s_all, predictions = [], [], [[] for _ in lambdas]
    k_orig, k_read, nh = 0., 0., 0
    for key, h, acts, s in stream(held, True):
        cache.append((key, h.cpu()))
        s_all.append(s.cpu())
        for li, (w, _) in enumerate(solutions):
            predictions[li].append((acts.double() @ w).cpu())
        for j in range(0, len(h), chunk):
            z = model.lm_head(h[j:j+chunk]).float()
            target = log_probs(z.double()+b)
            k_orig += kl_sum(target, log_probs(z))
            k_read += kl_sum(target, log_probs(z.double()+shift))
        nh += len(h)
    assert nh > 1 and k_orig > 0
    held_report = dict(sequences=held, tokens=nh, kl_target_orig=k_orig/nh, kl_target_readout=k_read/nh)
    reports, best_weight, best = [], None, None
    for li, (lam, (w, ridge)) in enumerate(zip(lambdas, solutions)):
        delta = torch.outer(u, w)
        assert delta.shape == down.weight.shape and torch.isfinite(delta).all()
        try:
            down.weight.copy_((original.float()+delta.float()).to(original.dtype))
            assert torch.isfinite(down.weight).all()
            kn, ko, count, batches_seen = 0., 0., 0, 0
            change = torch.zeros(len(top), device=W.device, dtype=torch.float64)
            for ci, (key, hn, _, _) in enumerate(stream(held, False)):
                old_key, ho = cache[ci]
                assert key == old_key and ho.shape == hn.shape
                for j in range(0, len(hn), chunk):
                    zo = model.lm_head(ho[j:j+chunk].to(W.device)).float()
                    zn = model.lm_head(hn[j:j+chunk]).float()
                    lo, ln = log_probs(zo), log_probs(zn)
                    kn += kl_sum(log_probs(zo.double()+b), ln)
                    ko += kl_sum(ln, lo)
                    change += (ln[:, top_gpu]-lo[:, top_gpu]).sum(0)
                count += len(hn); batches_seen += 1
            assert count == nh and batches_seen == len(cache)
            item = dict(relative_lambda=lam, ridge=ridge, kl_target_new=kn/nh,
                        reduction=1-kn/k_orig, kl_new_orig=ko/nh,
                        coefficient=coefficient_metrics(torch.cat(s_all), torch.cat(predictions[li])),
                        mean_logp_change=(change/nh).cpu().tolist(),
                        token_changes=[dict(token, mean_logp_change=float(value))
                                       for token, value in zip(top_tokens, (change/nh).cpu().tolist())],
                        delta_fro=float(delta.norm()),
                        realized_delta_fro=float((down.weight.float()-original.float()).norm()))
            assert np.isfinite(kn) and np.isfinite(ko)
            reports.append(item)
            print(f'lambda={lam:g} kl_target_new={kn/nh:.8g} reduction={1-kn/k_orig:.8g} '
                  f'kl_new_orig={ko/nh:.8g} coefficient={item["coefficient"]}', flush=True)
            if best is None or kn/nh < best['kl_target_new']:
                best = item
                best_weight = down.weight.detach().cpu().clone()
        finally:
            down.weight.copy_(original)
        del delta
    build = None
    if args.build:
        from rot_adt import verified_save
        try:
            down.weight.copy_(best_weight)
            build = verified_save(model, args.rec, out/args.build, {len(model.model.layers)-1})
            build['relative_lambda'] = best['relative_lambda']
        finally:
            down.weight.copy_(original)
    write_results(out, args=vars(args), sha256=hashes, norm_check=checked[2], readout=readout,
                  fit=dict(sequences=fit, tokens=n, s_mean=ss/n, s_std=np.sqrt(max(0., ss2/n-(ss/n)**2))),
                  held=held_report, lambdas=reports, top_tokens=top_tokens,
                  best_lambda=best['relative_lambda'], build=build, seconds=time.monotonic()-start)


if __name__ == '__main__':
    main()
