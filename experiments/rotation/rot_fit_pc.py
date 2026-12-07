"""Variants of the rotation fit suggested by the PRH project's records (2026-12-03, line S2-rotation-diff).
Usage: python rot_fit_pc.py --src DIR --rec DIR --source SOURCE_NPZ --ref-rot ROT_NPZ --ref-json ROT_JSON --file DIFF_DIR
                            --pairs 15:19+19:27 [--pcs 1+2+4+8] [--nce-steps 1000] --out DIR

For each (source layer s, recipient layer t) pair, on the reference fit's own fit sequences (rot.json's partition):
  base    centred orthogonal Procrustes, as rot_fit.py (reproduces its mapped direction; the cosine is reported)
  meanrm  base, with the component along the recipient's mean state removed from the mapped direction
          (PRH (529): a direction carried through a map still held the mapped mean)
  pcK     the K leading principal directions of each side are projected out before the fit and from the source direction
          (PRH 93.56 / 93.60: an LLM's states have a leading component the other side cannot predict)
  nce     the rotation refined with a symmetric contrastive loss over paired states, started from base and kept
          orthogonal by R = R0 expm(A - A^T) (PRH (634), (637): a contrastive rotation beat the least-squares one)
Only the small map is fitted; no model weight is touched. Each variant is written as <out>/<variant>/rot.npz + rot.json
in rot_fit.py's format (the reference file with the fitted pairs' rows of u_map replaced), so rot_proxy.py and
rot_build.py run on it unchanged. <out>/variants.json: per pair and variant the held-out correlation of x.u with y.v
(the diagnostic sequences), the cosine to base, and for pcK the share of the source direction inside the removed space.
"""
import argparse
import json
import os
import numpy as np
import torch
from common import batches, collate, load_hf
from rot_common import procrustes
from stamp_file import sha256


def unit(v):
    n = float(v.norm())
    assert n > 0 and np.isfinite(n)
    return v / n


def nce_rotation(R0, X, Y, steps, seed, tau=0.05, batch=4096, lr=1e-3):
    """R = R0 expm(A - A^T) minimising a symmetric InfoNCE between rows of X R^T and Y (both centred)."""
    g = torch.Generator(device=X.device).manual_seed(seed)
    R0 = R0.float()
    A = torch.zeros(R0.shape[1], R0.shape[1], device=X.device, requires_grad=True)
    opt = torch.optim.Adam([A], lr=lr)
    Xn = torch.nn.functional.normalize(X.float(), dim=1)
    Yn = torch.nn.functional.normalize(Y.float(), dim=1)
    first = last = None
    with torch.enable_grad():
        for step in range(steps):
            idx = torch.randint(0, len(Xn), (min(batch, len(Xn)),), device=X.device, generator=g)
            R = R0 @ torch.matrix_exp(A - A.T)
            z = torch.nn.functional.normalize(Xn[idx] @ R.T, dim=1)
            logits = z @ Yn[idx].T / tau
            target = torch.arange(len(idx), device=X.device)
            loss = 0.5 * (torch.nn.functional.cross_entropy(logits, target) + torch.nn.functional.cross_entropy(logits.T, target))
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = float(loss.detach()) if first is None else first
            last = float(loss.detach())
    R = (R0 @ torch.matrix_exp(A.detach() - A.detach().T)).double()
    err = float((R.T @ R - torch.eye(R.shape[1], device=R.device, dtype=torch.float64)).abs().max())
    assert err < 1e-3, err
    return R, dict(loss_first=first, loss_last=last, orthogonality_error=err, steps=steps, tau=tau, batch=batch, lr=lr)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    for key in ('src', 'rec', 'source', 'ref-rot', 'ref-json', 'file', 'pairs', 'out'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--pcs', default='1+2+4+8')
    p.add_argument('--nce-steps', type=int, default=1000)
    p.add_argument('--nce-pairs', type=int, default=200000)
    p.add_argument('--skip-first', type=int, default=16)
    p.add_argument('--max-tok', type=int, default=8192)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    assert torch.cuda.is_available()
    pairs = [tuple(int(x) for x in q.split(':')) for q in a.pairs.split('+')]
    assert len(set(pairs)) == len(pairs) and all(len(q) == 2 for q in pairs)
    pcs = [int(x) for x in a.pcs.split('+')] if a.pcs else []
    source, ref = np.load(a.source), np.load(a.ref_rot)
    with open(a.ref_json) as f:
        meta = json.load(f)
    assert meta['sha256']['rec'] == sha256(os.path.join(a.rec, 'model.safetensors')), 'reference fit is for another recipient'
    assert meta['sha256']['seqs'] == sha256(os.path.join(a.file, 'seqs.jsonl')) and meta['sha256']['source'] == sha256(a.source)
    with open(os.path.join(a.src, 'tokenizer.json'), 'rb') as f, open(os.path.join(a.rec, 'tokenizer.json'), 'rb') as g:
        assert f.read() == g.read(), 'tokenizers differ'
    with open(os.path.join(a.file, 'seqs.jsonl')) as f:
        seqs = [(r['ids'], r['start'], r['id']) for r in map(json.loads, f)]
    parts = meta['partition']
    src, rec = load_hf(a.src, torch.bfloat16), load_hf(a.rec, torch.bfloat16)
    slayers, tlayers = sorted({s for s, _ in pairs}), sorted({t for _, t in pairs})
    assert all(s in source['layers'] for s in slayers) and all(0 <= t < len(rec.model.layers) for t in tlayers)
    ds = src.model.layers[0].mlp.down_proj.weight.shape[0]
    dt = rec.model.layers[0].mlp.down_proj.weight.shape[0]
    z64 = dict(device='cuda', dtype=torch.float64)
    sx = {s: torch.zeros(ds, **z64) for s in slayers}
    Sxx = {s: torch.zeros(ds, ds, **z64) for s in slayers}
    sy = {t: torch.zeros(dt, **z64) for t in tlayers}
    Syy = {t: torch.zeros(dt, dt, **z64) for t in tlayers}
    Syx = {q: torch.zeros(dt, ds, **z64) for q in pairs}

    def states(indices):
        sub = [seqs[i] for i in indices]
        for idx in batches(sub, a.max_tok, a.seed, shuffle=False):
            ids, att, _, _ = collate(sub, idx)
            mask = att.bool() & (torch.arange(ids.shape[1], device=ids.device)[None, :] >= a.skip_first)
            if not mask.any():
                continue
            hs = src.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
            xs = {s: hs[s + 1][mask].double() for s in slayers}
            del hs
            hr = rec.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
            ys = {t: hr[t + 1][mask].double() for t in tlayers}
            del hr
            yield xs, ys

    total = sum(max(0, len(seqs[i][0]) - a.skip_first) for i in parts['fit'])
    keep = min(1.0, a.nce_pairs / max(1, total))
    gen = torch.Generator(device='cuda').manual_seed(a.seed)
    sample_x = {s: [] for s in slayers}
    sample_y = {t: [] for t in tlayers}
    n = 0
    for xs, ys in states(parts['fit']):
        count = len(xs[slayers[0]])
        pick = torch.rand(count, device='cuda', generator=gen) < keep
        for s in slayers:
            sx[s] += xs[s].sum(0)
            Sxx[s].addmm_(xs[s].T, xs[s])
            sample_x[s].append(xs[s][pick].float().cpu())
        for t in tlayers:
            sy[t] += ys[t].sum(0)
            Syy[t].addmm_(ys[t].T, ys[t])
            sample_y[t].append(ys[t][pick].float().cpu())
        for s, t in pairs:
            Syx[s, t].addmm_(ys[t].T, xs[s])
        n += count
        print('fit tokens', n, flush=True)
    assert n > max(ds, dt)
    sample_x = {s: torch.cat(v) for s, v in sample_x.items()}
    sample_y = {t: torch.cat(v) for t, v in sample_y.items()}
    names = ['base', 'meanrm'] + ['pc%d' % k for k in pcs] + (['nce'] if a.nce_steps > 0 else [])
    vecs = {name: {} for name in names}
    report = dict(pairs=[list(q) for q in pairs], fit_tokens=int(n), nce_sample=int(len(next(iter(sample_x.values())))), variants={})
    for s, t in pairs:
        u = torch.as_tensor(source['u_%d' % s], **z64)
        assert u.shape == (ds,) and abs(float(u.norm()) - 1) < 1e-6
        Rm, k, mx, my = procrustes(n, sx[s], sy[t], Syx[s, t], Sxx[s].trace(), Syy[t].trace())
        v0 = unit(Rm @ u)
        refv = torch.as_tensor(ref['u_map_%d' % s][t], **z64)
        info = dict(scale=float(k), cos_base_to_reference=float(v0 @ refv))
        assert info['cos_base_to_reference'] > 0.99, ('base does not reproduce rot_fit.py', s, t, info)
        vecs['base'][s, t] = v0
        mhat = unit(my)
        info['cos_base_to_recipient_mean'] = float(v0 @ mhat)
        info['cos_u_to_source_mean'] = float(u @ unit(mx))
        vecs['meanrm'][s, t] = unit(v0 - (v0 @ mhat) * mhat)
        Cc = Syx[s, t] - n * torch.outer(my, mx)
        ex = torch.linalg.eigh(Sxx[s] - n * torch.outer(mx, mx))
        ey = torch.linalg.eigh(Syy[t] - n * torch.outer(my, my))
        info['source_top_pc_share'] = [float(x) for x in (ex.eigenvalues.flip(0)[:8] / ex.eigenvalues.sum())]
        info['recipient_top_pc_share'] = [float(x) for x in (ey.eigenvalues.flip(0)[:8] / ey.eigenvalues.sum())]
        for kk in pcs:
            Vx, Vy = ex.eigenvectors[:, -kk:], ey.eigenvectors[:, -kk:]
            pu = u - Vx @ (Vx.T @ u)
            C = Cc - Vy @ (Vy.T @ Cc)
            C = C - (C @ Vx) @ Vx.T
            U, _, Vh = torch.linalg.svd(C, full_matrices=False)
            vecs['pc%d' % kk][s, t] = unit((U @ Vh) @ pu)
            info['pc%d_share_of_u_removed' % kk] = float(1 - pu @ pu)
        if a.nce_steps > 0:
            X = sample_x[s].cuda().double() - mx
            Y = sample_y[t].cuda().double() - my
            Rn, stat = nce_rotation(Rm, X, Y, a.nce_steps, a.seed)
            vecs['nce'][s, t] = unit(Rn @ u)
            info['nce'] = stat
            del X, Y
        for name in names:
            info['cos_%s_to_base' % name] = float(vecs[name][s, t] @ v0)
        report['variants']['%d:%d' % (s, t)] = info
        print('pair', s, t, {k2: (round(v2, 4) if isinstance(v2, float) else v2) for k2, v2 in info.items() if k2.startswith('cos_')}, flush=True)
    del Sxx, Syy, Syx, sample_x, sample_y
    # held-out correlation of x.u with y.v on the diagnostic sequences
    acc = {(name, q): torch.zeros(6, **z64) for name in names for q in pairs}
    for xs, ys in states(parts['diagnostic']):
        for s, t in pairs:
            pa = xs[s] @ torch.as_tensor(source['u_%d' % s], **z64)
            for name in names:
                pb = ys[t] @ vecs[name][s, t]
                acc[name, (s, t)] += torch.stack([torch.tensor(float(len(pa)), **z64), pa.sum(), pb.sum(), (pa * pb).sum(), (pa * pa).sum(), (pb * pb).sum()])
    for (name, (s, t)), v in acc.items():
        m, sa, sb, sab, saa, sbb = [float(x) for x in v]
        corr = (sab - sa * sb / m) / max(1e-30, ((saa - sa * sa / m) * (sbb - sb * sb / m)) ** 0.5)
        report['variants']['%d:%d' % (s, t)]['corr_%s' % name] = corr
    os.makedirs(a.out, exist_ok=True)
    for name in names:
        out = {key: ref[key].copy() for key in ref.files}
        for (s, t), v in vecs[name].items():
            out['u_map_%d' % s][t] = v.float().cpu().numpy()
            assert abs(float(np.linalg.norm(out['u_map_%d' % s][t])) - 1) < 1e-5
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, 'rot.npz'), **out)
        hashes = dict(meta['sha256'])
        hashes['rot'] = sha256(os.path.join(d, 'rot.npz'))
        with open(os.path.join(d, 'rot.json'), 'w') as f:
            json.dump(dict(sha256=hashes, partition=parts, method='rot_fit_pc: ' + name, fitted_pairs=[list(q) for q in pairs],
                           reference=dict(rot=a.ref_rot, rot_json=a.ref_json)), f, indent=1)
    with open(os.path.join(a.out, 'variants.json'), 'w') as f:
        json.dump(report, f, indent=1)
    for q, info in report['variants'].items():
        print(q, {k2: round(v2, 4) for k2, v2 in info.items() if k2.startswith('corr_')}, flush=True)


if __name__ == '__main__':
    main()
