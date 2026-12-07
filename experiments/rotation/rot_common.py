"""Pure rotation-port mathematics (2026-11-26).
Usage: imported by rot_source.py, rot_fit.py, rot_proxy.py and rot_build.py.
"""
import numpy as np
import torch


def down_proj_name(keys, layer):
    assert isinstance(layer, int) and layer >= 0
    names = [k for k in keys if k.endswith('layers.%d.mlp.down_proj.weight' % layer)]
    assert len(names) == 1, names
    return names[0]


def strong_rows(ids, lp_b, lp_e):
    assert ids.ndim == 2 and ids.shape == lp_b.shape == lp_e.shape
    valid = ids >= 0
    assert np.isfinite(lp_b[valid]).all() and np.isfinite(lp_e[valid]).all()
    return (valid.sum(1) >= 2) & (np.where(valid, lp_b, -np.inf).argmax(1) !=
                                      np.where(valid, lp_e, -np.inf).argmax(1))


def partition(n_seq, offset, strong, seq_lens, args):
    assert len(offset) == n_seq + 1 and len(seq_lens) == n_seq
    assert offset[0] == 0 and offset[-1] == len(strong) and np.all(np.diff(offset) >= 0)
    assert args.skip_first >= 0 and args.max_fit_tokens > 0
    loop = list(range(0, n_seq, 3))
    rand = list(range(2, n_seq, 3))
    assert 0 < args.n_loop <= len(loop) and 2 <= args.n_rand <= len(rand)
    counts = [int(strong[offset[i]:offset[i + 1]].sum()) for i in range(n_seq)]
    loop = sorted(loop, key=lambda i: (-counts[i], i))[:args.n_loop]
    rand = [rand[round(k * (len(rand) - 1) / (args.n_rand - 1))] for k in range(args.n_rand)]

    def take(indices, limit):
        result, total = [], 0
        for i in indices:
            if total >= limit:
                break
            result.append(i)
            total += max(0, seq_lens[i] - args.skip_first)
        assert total > 0, 'empty fit/diagnostic token set'
        return result

    fit = take(range(1, n_seq, 3), args.max_fit_tokens)
    diag = take([i for i in range(2, n_seq, 3) if i not in rand], 40000)
    assert not set(fit) & (set(loop) | set(rand))
    return dict(fit=fit, diagnostic=diag, loop=loop, random=rand)


def select_columns(v, W, rule, src_cols=None, read=None):
    assert W.ndim == 2 and v.shape == (W.shape[0],)
    if read is not None:
        assert read.shape == v.shape
        if isinstance(W, torch.Tensor):
            assert torch.isfinite(v).all() and torch.isfinite(read).all()
            b = (read.to(device=W.device, dtype=torch.float32) @ W.float()).detach().cpu().numpy()
        else:
            assert np.isfinite(v).all() and np.isfinite(read).all()
            b = np.asarray(read) @ W
    elif isinstance(W, torch.Tensor):
        assert torch.isfinite(v).all() and abs(float(v.float().norm()) - 1) < 1e-5
        b = (v.to(device=W.device, dtype=torch.float32) @ W.float()).detach().cpu().numpy()
    else:
        assert np.isfinite(v).all() and abs(float(np.linalg.norm(v)) - 1) < 1e-5
        b = np.asarray(v) @ W
    assert np.isfinite(b).all()
    if rule == 'src':
        # The caller checks the source shape and layer, unavailable from cols alone.
        assert src_cols is not None
        cols = np.asarray(src_cols)
        assert cols.ndim == 1 and np.issubdtype(cols.dtype, np.integer)
    elif rule == 'all':
        cols = np.arange(W.shape[1])
    else:
        kind, value = rule.split(':')
        assert kind in ('top', 'frac')
        if kind == 'top':
            k = int(value)
        else:
            f = float(value)
            assert 0 < f <= 1
            k = round(f * W.shape[1])
        assert 0 < k <= W.shape[1]
        cols = np.argsort(-np.abs(b), kind='stable')[:k]
    assert len(cols) > 0 and len(np.unique(cols)) == len(cols)
    assert np.all((cols >= 0) & (cols < W.shape[1]))
    return np.sort(cols).astype(np.int64)


@torch.no_grad()
def apply_edit(W, v, cols, beta, read=None):
    assert W.ndim == 2 and v.shape == (W.shape[0],) and np.isfinite(beta)
    v = v.to(device=W.device, dtype=torch.float32)
    if read is None:
        assert torch.isfinite(v).all() and abs(float(v.norm()) - 1) < 1e-5
    else:
        assert read.shape == v.shape
        read = read.to(device=W.device, dtype=torch.float32)
        assert torch.isfinite(v).all() and torch.isfinite(read).all()
        assert abs(float(read @ v) - 1) < 1e-4
    c = torch.as_tensor(cols, device=W.device)
    assert c.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    c = c.long()
    assert c.ndim == 1 and c.numel() > 0 and c.unique().numel() == c.numel()
    assert int(c.min()) >= 0 and int(c.max()) < W.shape[1]
    original = W[:, c].clone()
    old = original.float()
    b = v @ old if read is None else read @ old
    assert float(b.square().sum()) > 0 and torch.isfinite(old).all()
    edited = (old - float(beta) * torch.outer(v, b)).to(W.dtype)
    assert torch.isfinite(edited).all(), 'nonfinite edited weights'
    W[:, c] = edited
    new = W[:, c].float()
    change = float((new - old).norm())
    if read is not None:
        return original, dict(n_cols=len(cols), change_fro=change,
                              change_relative=change / float(old.norm()),
                              ratio=float(((read @ new) * b).sum() / b.square().sum()),
                              read_norm=float(read.norm()), write_norm=float(v.norm()))
    return original, dict(n_cols=len(cols), change_fro=change,
                          change_relative=change / float(old.norm()),
                          ratio=float(((v @ new) * b).sum() / b.square().sum()))


@torch.no_grad()
def restore_edit(W, cols, original):
    c = torch.as_tensor(cols, device=W.device, dtype=torch.long)
    assert original.shape == W[:, c].shape and original.dtype == W.dtype
    W[:, c] = original


def procrustes(n, sx, sy, syx, sxx, syy):
    is_torch = isinstance(sx, torch.Tensor)
    cast = (lambda a: torch.as_tensor(a, dtype=torch.float64, device=sx.device)) if is_torch else (lambda a: np.asarray(a, dtype=np.float64))
    sx, sy, syx, sxx, syy = [cast(a) for a in (sx, sy, syx, sxx, syy)]
    assert n > 1 and syx.shape == (len(sy), len(sx)) and len(sy) >= len(sx)
    mx, my = sx / n, sy / n
    outer = torch.outer if is_torch else np.outer
    ex, ey = sxx - n * (mx * mx).sum(), syy - n * (my * my).sum()
    assert float(ex) > 0 and float(ey) > 0
    svd = torch.linalg.svd if is_torch else np.linalg.svd
    U, _, Vh = svd(syx - n * outer(my, mx), full_matrices=False)
    return U @ Vh, (ey / ex) ** 0.5, mx, my


def target_kl(lp_full_base, lp_full_edit, U, d):
    assert lp_full_base.dtype == lp_full_edit.dtype == d.dtype == torch.float32
    assert lp_full_base.shape == lp_full_edit.shape and lp_full_base.ndim == 2
    assert U.shape == d.shape and U.shape[0] == lp_full_base.shape[0]
    assert U.dtype == torch.int64 and torch.all(U >= -1) and torch.all(U < lp_full_base.shape[1])
    valid = U >= 0
    sorted_u = U.sort(1).values
    assert not torch.any((sorted_u[:, 1:] == sorted_u[:, :-1]) & (sorted_u[:, 1:] >= 0)), 'duplicate support id'
    assert torch.all(d[~valid] == 0) and torch.isfinite(d).all()
    assert torch.isfinite(lp_full_base).all() and torch.isfinite(lp_full_edit).all()
    # Vocabulary tiles bound temporary float64 allocations even at V=248320.
    # An fp32 log-softmax sums to 1 only to about 1e-6. Where a model is near-deterministic on a
    # stored slot that d lowers strongly, Z is of that order, so 1 - p(U) went negative (9B: Z <= 0)
    # and the KLs came out negative (0.8B self-port: reduction 1.04). Rows are renormalised in
    # float64 and the mass off U is summed directly, so it is >= 0 by construction (2026-11-26).
    n, V, T = lp_full_base.shape[0], lp_full_base.shape[1], 4096
    lse_b = torch.full((n,), -float('inf'), dtype=torch.float64, device=U.device)
    lse_e = lse_b.clone()
    for j in range(0, V, T):
        lse_b = torch.logaddexp(lse_b, lp_full_base[:, j:j + T].double().logsumexp(1))
        lse_e = torch.logaddexp(lse_e, lp_full_edit[:, j:j + T].double().logsumexp(1))
    rest = torch.zeros(n, dtype=torch.float64, device=U.device)
    off_delta = torch.zeros_like(rest)
    edit_kl = torch.zeros_like(rest)
    for j in range(0, V, T):
        lp = lp_full_base[:, j:j + T].double() - lse_b[:, None]
        le = lp_full_edit[:, j:j + T].double() - lse_e[:, None]
        pb = lp.exp()
        edit_kl += (le.exp() * (le - lp)).sum(1)
        local = U - j
        r, c = (valid & (local >= 0) & (local < lp.shape[1])).nonzero(as_tuple=True)
        off = torch.ones_like(pb)
        off[r, local[r, c]] = 0
        rest += (pb * off).sum(1)
        off_delta += (pb * (lp - le) * off).sum(1)
    lp = lp_full_base.gather(1, U.clamp_min(0)).double() - lse_b[:, None]
    le = lp_full_edit.gather(1, U.clamp_min(0)).double() - lse_e[:, None]
    pu = lp.exp() * valid
    d = d.double()
    assert torch.all(rest >= 0)
    tilted = pu * d.exp()
    Z = rest + tilted.sum(1)
    assert torch.all(Z > 0) and torch.isfinite(Z).all()
    lz = Z.log()
    qu = tilted / Z[:, None]
    kb = (qu * d).sum(1) - lz
    ke = (qu * (lp + d - lz[:, None] - le)).sum(1)
    ke += (off_delta - lz * rest) / Z
    # All three are KL divergences of normalised distributions: a negative row is a numerical bug.
    for kl in (kb, ke, edit_kl):
        assert torch.all(kl > -1e-8), float(kl.min())
    return kb, ke, edit_kl
