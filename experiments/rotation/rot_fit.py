"""Fit residual-space rotations and held-out diagnostics (2026-11-26).
Usage: python rot_fit.py --src DIR --rec DIR --source SOURCE_NPZ --file DIFF_DIR --out DIR
"""
import argparse
import json
import os
import time
import numpy as np
import torch
from common import batches, collate, load_hf
from rot_common import partition, procrustes, strong_rows
from stamp_file import sha256


def read_diff(path):
    with open(os.path.join(path, 'seqs.jsonl')) as f:
        seqs = [(r['ids'], r['start'], r['id']) for r in map(json.loads, f)]
    assert seqs
    for ids, start, _ in seqs:
        assert isinstance(start, int) and 1 <= start < len(ids)
        assert all(isinstance(i, int) and 0 <= i < 248320 for i in ids)
    with np.load(os.path.join(path, 'labels.npz')) as z:
        lab = {k: z[k] for k in ('ids', 'lp_b', 'lp_e', 'ctail', 'offset')}
    U, off = lab['ids'], lab['offset']
    assert U.dtype == np.int32 and U.ndim == 2 and U.shape[1] == 40
    assert np.all((U >= -1) & (U < 248320))
    su = np.sort(U, axis=1)
    assert not np.any((su[:, 1:] == su[:, :-1]) & (su[:, 1:] >= 0))
    assert off.dtype == np.int64 and off.shape == (len(seqs) + 1,) and off[0] == 0 and off[-1] == len(U)
    assert np.array_equal(np.diff(off), [len(s[0]) - s[1] for s in seqs])
    for key in ('lp_b', 'lp_e'):
        assert lab[key].shape == U.shape and lab[key].dtype == np.float16
        assert np.isfinite(lab[key][U >= 0]).all()
    assert lab['ctail'].shape == (len(U),) and lab['ctail'].dtype == np.float32
    assert np.isfinite(lab['ctail']).all()
    lab['strong'] = strong_rows(U, lab['lp_b'], lab['lp_e'])
    lab['d'] = lab['lp_e'].astype(np.float32) - lab['lp_b'].astype(np.float32) - lab['ctail'][:, None]
    lab['d'][U < 0] = 0
    return seqs, lab


def corr_sums(x, y):
    return torch.stack([x.sum(0), y.sum(0), (x*x).sum(0), (y*y).sum(0), (x*y).sum(0)])


def correlation(n, sums):
    sx, sy, xx, yy, xy = sums
    vx, vy = xx - sx*sx/n, yy - sy*sy/n
    assert torch.all(vx > 0) and torch.all(vy > 0), 'undefined Pearson correlation'
    return (xy - sx*sy/n) / torch.sqrt(vx*vy)


def least_squares(n, sx, sy, syx, sxx, ridge=1e-6):
    """Centred least-squares map from streamed full second moments (float64)."""
    assert n > 1 and np.isfinite(ridge) and ridge >= 0
    sx, sy, syx, sxx = [torch.as_tensor(x, dtype=torch.float64, device=sx.device)
                         for x in (sx, sy, syx, sxx)]
    ds = sx.numel()
    assert sx.shape == (ds,) and sy.ndim == 1 and len(sy) >= ds
    assert syx.shape == (len(sy), ds) and sxx.shape == (ds, ds)
    assert all(torch.isfinite(x).all() for x in (sx, sy, syx, sxx))
    mx, my = sx / n, sy / n
    Cxx = sxx - n * torch.outer(mx, mx)
    Cyx = syx - n * torch.outer(my, mx)
    assert float(Cxx.trace()) > 0
    regularized = Cxx + ridge * Cxx.trace() / ds * torch.eye(ds, device=sx.device, dtype=sx.dtype)
    M = torch.linalg.solve(regularized, Cyx.T).T
    assert torch.isfinite(M).all()
    return M


def least_squares_directions(M, directions, ridge=1e-6):
    """Rows are source directions; return write/read rows and pre-normalisation pairing."""
    assert M.dtype == directions.dtype == torch.float64
    assert directions.ndim == 2 and directions.shape[1] == M.shape[1]
    assert np.isfinite(ridge) and ridge >= 0
    assert torch.isfinite(M).all() and torch.isfinite(directions).all()
    gram = M.T @ M
    assert float(gram.trace()) > 0
    regularized = gram + ridge * gram.trace() / len(gram) * torch.eye(len(gram), device=M.device, dtype=M.dtype)
    write = directions @ M.T
    read0 = (M @ torch.linalg.solve(regularized, directions.T)).T
    av0 = (read0 * write).sum(1)
    assert torch.isfinite(av0).all() and torch.all(av0 > .5), av0
    read = read0 / av0[:, None]
    assert torch.isfinite(write).all() and torch.isfinite(read).all()
    return write, read, av0


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    for key in ('src', 'rec', 'source', 'file', 'out'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--src-layers', default='15,19')
    for key, default in [('skip-first', 16), ('max-fit-tokens', 400000), ('n-loop', 12), ('n-rand', 8),
                         ('n-random', 4), ('seed', 0), ('max-tok', 8192)]:
        p.add_argument('--' + key, type=int, default=default)
    p.add_argument('--ridge', type=float, default=1e-6)
    a = p.parse_args()
    assert np.isfinite(a.ridge) and a.ridge >= 0
    assert torch.cuda.is_available() and a.n_random > 0 and a.max_tok > 0
    with open(os.path.join(a.src, 'tokenizer.json'), 'rb') as f, open(os.path.join(a.rec, 'tokenizer.json'), 'rb') as g:
        assert f.read() == g.read(), 'tokenizers differ'
    seqs, lab = read_diff(a.file)
    parts = partition(len(seqs), lab['offset'], lab['strong'], [len(s[0]) for s in seqs], a)
    source = np.load(a.source)
    layers = [int(x) for x in a.src_layers.replace('+', ',').split(',')]  # public: '+' also separates values: commas break some job schedulers' variable lists.
    assert len(set(layers)) == len(layers) and all(s in source['layers'] for s in layers)
    from rot_xcommon import checkpoint_hash
    src_path = os.path.join(a.src, 'model.safetensors')
    rec_path = os.path.join(a.rec, 'model.safetensors')
    src_hash = sha256(src_path) if os.path.isfile(src_path) else checkpoint_hash(a.src)
    rec_hash = sha256(rec_path) if os.path.isfile(rec_path) else checkpoint_hash(a.rec)
    src = load_hf(a.src, torch.bfloat16)
    rec = load_hf(a.rec, torch.bfloat16)
    L = len(rec.model.layers)
    ds, dt = src.model.layers[0].mlp.down_proj.weight.shape[0], rec.model.layers[0].mlp.down_proj.weight.shape[0]
    assert dt >= ds and all(0 <= s < len(src.model.layers) for s in layers)
    device = torch.cuda.get_device_name()
    print('device', device, 'fit sequences', len(parts['fit']), flush=True)
    sx = {s: torch.zeros(ds, device='cuda', dtype=torch.float64) for s in layers}
    sy = torch.zeros(L, dt, device='cuda', dtype=torch.float64)
    xx = {s: torch.zeros((), device='cuda', dtype=torch.float64) for s in layers}
    xxf = {s: torch.zeros(ds, ds, device='cuda', dtype=torch.float64) for s in layers}
    yy = torch.zeros(L, device='cuda', dtype=torch.float64)
    yx = {s: torch.zeros(L, dt, ds, device='cuda', dtype=torch.float64) for s in layers}

    def states(indices):
        sub = [seqs[i] for i in indices]
        for idx in batches(sub, a.max_tok, a.seed, shuffle=False):
            ids, att, _, _ = collate(sub, idx)
            mask = att.bool() & (torch.arange(ids.shape[1], device=ids.device)[None, :] >= a.skip_first)
            if not mask.any():
                continue
            hs = src.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
            hr = rec.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
            yield {s: hs[s + 1][mask].double() for s in layers}, [hr[t + 1][mask] for t in range(L)]

    n, start = 0, time.monotonic()
    for xs, ys in states(parts['fit']):
        count = len(xs[layers[0]])
        for s in layers:
            sx[s] += xs[s].sum(0)
            xx[s] += xs[s].square().sum()
            xxf[s].addmm_(xs[s].T, xs[s])
        for t, raw in enumerate(ys):
            y = raw.double()
            sy[t] += y.sum(0)
            yy[t] += y.square().sum()
            for s in layers:
                yx[s][t].addmm_(y.T, xs[s])
        n += count
        print('fit', device, 'tokens', n, 'tokens/s', n/(time.monotonic()-start), flush=True)
    assert n > 1
    maps, output, stats = {}, {}, {}
    ls_maps = {}
    rng = np.random.default_rng(a.seed)
    for s in layers:
        u = torch.as_tensor(source['u_%d' % s], device='cuda', dtype=torch.float64)
        assert u.shape == (ds,) and abs(float(u.norm())-1) < 1e-6
        random = rng.standard_normal((a.n_random, ds))
        random /= np.linalg.norm(random, axis=1, keepdims=True)
        r = torch.as_tensor(random, device='cuda')
        um, rm = [], []
        lw, la, lrw, lra = [], [], [], []
        for t in range(L):
            Rm, k, mx, my = procrustes(n, sx[s], sy[t], yx[s][t], xx[s], yy[t])
            mapped = Rm @ u
            norm = float(mapped.norm())
            assert norm > 0
            mapped /= norm
            rr = r @ Rm.T
            rr /= rr.norm(dim=1, keepdim=True)
            um.append(mapped.cpu().numpy())
            rm.append(rr.cpu().numpy())
            M = least_squares(n, sx[s], sy[t], yx[s][t], xxf[s], a.ridge)
            write, read, av0 = least_squares_directions(M, torch.cat([u[None], r]), a.ridge)
            lw.append(write[0].cpu().numpy().astype(np.float32))
            la.append(read[0].cpu().numpy().astype(np.float32))
            lrw.append(write[1:].cpu().numpy().astype(np.float32))
            lra.append(read[1:].cpu().numpy().astype(np.float32))
            ls_maps[s, t] = (M.cpu(), read.cpu())
            item = dict(scale=float(k), norm_Ru=norm, ls_av0=float(av0[0]),
                        ls_norm_v=float(write[0].norm()), ls_norm_a=float(read[0].norm()))
            if src_hash == rec_hash and t == s:
                err = float((Rm - torch.eye(ds, device='cuda', dtype=torch.float64)).abs().max())
                item['self_max_abs_R_minus_I'] = err
                assert err < 1e-3, err
                err_m = float((M - torch.eye(ds, device='cuda', dtype=torch.float64)).abs().max())
                item['self_max_abs_M_minus_I'] = err_m
                assert err_m < 1e-3, err_m
            stats['%d:%d' % (s, t)] = item
            maps[s, t] = (Rm.cpu(), float(k), mx.cpu(), my.cpu())
            print('rotation', s, t, flush=True)
        output['u_map_%d' % s] = np.stack(um)
        output['r_src_%d' % s] = random
        output['r_map_%d' % s] = np.stack(rm, axis=1)
        output['l_write_%d' % s] = np.stack(lw)
        output['l_read_%d' % s] = np.stack(la)
        output['lr_write_%d' % s] = np.stack(lrw, axis=1)
        output['lr_read_%d' % s] = np.stack(lra, axis=1)
        del yx[s]
    del Rm, M, write, read, sx, sy, xx, xxf, yy, yx
    accum = {(s,t): [0., 0., 0., torch.zeros(5, a.n_random+1, dtype=torch.float64, device='cuda')]
             for s in layers for t in range(L)}
    ls_accum = {(s,t): [0., torch.zeros(5, a.n_random+1, dtype=torch.float64, device='cuda')]
                for s in layers for t in range(L)}
    nd, start = 0, time.monotonic()
    for xs, ys in states(parts['diagnostic']):
        for s in layers:
            dirs_x = torch.as_tensor(np.vstack([source['u_%d' % s], output['r_src_%d' % s]]), device='cuda')
            px = xs[s] @ dirs_x.T
            for t, raw in enumerate(ys):
                Rcpu, k, mxcpu, mycpu = maps[s,t]
                Rm, mx, my = Rcpu.cuda(), mxcpu.cuda(), mycpu.cuda()
                y = raw.double()
                pred, yc = k * ((xs[s] - mx) @ Rm.T), y - my
                den = pred.norm(dim=1) * yc.norm(dim=1)
                assert torch.all(den > 0), 'undefined cosine'
                ac = accum[s,t]
                ac[0] += float((yc-pred).square().sum())
                ac[1] += float(yc.square().sum())
                ac[2] += float(((pred*yc).sum(1)/den).sum())
                dirs_y = torch.as_tensor(np.vstack([output['u_map_%d' % s][t], output['r_map_%d' % s][:,t]]), device='cuda')
                ac[3] += corr_sums(px, y @ dirs_y.T)
                Mcpu, readcpu = ls_maps[s,t]
                M, read = Mcpu.cuda(), readcpu.cuda()
                ls_accum[s,t][0] += float((yc - (xs[s] - mx) @ M.T).square().sum())
                ls_accum[s,t][1] += corr_sums(px, y @ read.T)
                del M, read
        nd += len(xs[layers[0]])
        print('diagnostic', device, 'tokens', nd, 'tokens/s', nd/(time.monotonic()-start), flush=True)
    assert nd > 1
    for (s,t), (error, total, cos, cs) in accum.items():
        assert total > 0
        cr = correlation(nd, cs).cpu().tolist()
        ls_error, ls_cs = ls_accum[s,t]
        ls_cr = correlation(nd, ls_cs).cpu().tolist()
        stats['%d:%d' % (s,t)].update(ls_r2=1-ls_error/total, ls_corr_u=ls_cr[0], ls_corr_r=ls_cr[1:])
        stats['%d:%d' % (s,t)].update(r2=1-error/total, cos=cos/nd, corr_u=cr[0], corr_r=cr[1:])
    result = dict(pairs=stats, fit_tokens=n, diagnostic_tokens=nd, partition=parts, args=vars(a),
                  sha256=dict(src=src_hash, rec=rec_hash, source=sha256(a.source),
                              seqs=sha256(os.path.join(a.file,'seqs.jsonl')),
                              labels=sha256(os.path.join(a.file,'labels.npz'))))
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out,'rot.npz'), **output)
    result['sha256']['rot'] = sha256(os.path.join(a.out,'rot.npz'))
    with open(os.path.join(a.out,'rot.json'),'w') as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
