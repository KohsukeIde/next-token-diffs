"""Measure the recipient's own residual change inside/outside a source map.

One checkpoint is resident on the GPU at a time. Float32 residual caches live in
an automatically removed directory under --out. Map fitting uses the first
max-fit-tokens source tokens (before skip-first filtering), including a partial
last sequence; unlike rdiff_apply, no recorded-diff or 9/10 split is needed.
Own interventions cover every recipient position >= skip-first. Source patches
and source/own comparisons cover only aligned positions, with BOTH token indices
>= skip-first. Proxy scores retain the limit partition and all/FIT/HELD reports,
but exclude prediction positions below skip-first as required by this experiment.
Undefined energy ratios/cosines fail loudly; a zero spectrum needs zero directions.
"""
import argparse
import gc
import json
import tempfile
import time
from pathlib import Path

import numpy as np

RESULT_KEYS = {'args', 'sha256', 'pairs', 'geometry', 'levels', 'partition',
               'calibration_partition', 'pass_count', 'seconds'}


def project(v, basis):
    v, basis = np.asarray(v), np.asarray(basis)
    assert v.ndim == basis.ndim == 2 and v.shape[1] == basis.shape[0]
    assert 0 < basis.shape[1] <= basis.shape[0]
    assert np.isfinite(v).all() and np.isfinite(basis).all()
    assert np.allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-6)
    return (v @ basis) @ basis.T


def energy_share(v, basis):
    v = np.asarray(v, dtype=np.float64)
    assert np.sum(v * v) > 0
    return float(np.sum((v @ basis) ** 2) / np.sum(v * v))


def alignment(m, delta):
    m, delta = np.asarray(m, dtype=np.float64), np.asarray(delta, dtype=np.float64)
    assert m.shape == delta.shape and m.ndim == 2 and len(m) > 0
    assert np.isfinite(m).all() and np.isfinite(delta).all()
    mm, dd, dot = float(np.sum(m*m)), float(np.sum(delta*delta)), float(np.sum(m*delta))
    assert mm > 0 and dd > 0, 'undefined cosine or least-squares scalar'
    return dict(energy_weighted_cosine=dot / np.sqrt(mm * dd), scalar_a=dot / mm)


def principal_cosines(U, V):
    U, V = np.asarray(U, dtype=np.float64), np.asarray(V, dtype=np.float64)
    assert U.ndim == V.ndim == 2 and U.shape == V.shape and U.shape[1] > 0
    assert np.allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-6)
    assert np.allclose(V.T @ V, np.eye(V.shape[1]), atol=1e-6)
    return np.linalg.svd(U.T @ V, compute_uv=False).clip(0, 1).tolist()


def direction_counts(eigenvalues):
    e = np.asarray(eigenvalues, dtype=np.float64)
    assert e.ndim == 1 and len(e) and np.isfinite(e).all()
    assert e.min() >= -1e-8 * max(1., np.abs(e).max())
    e = np.sort(e.clip(0))[::-1]
    if e.sum() == 0:
        return {'50': 0, '90': 0}
    c = np.cumsum(e)
    return {str(p): int(np.searchsorted(c, p / 100 * c[-1]) + 1) for p in (50, 90)}


def top_subspace(moment, rank):
    moment = np.asarray(moment, dtype=np.float64)
    assert moment.ndim == 2 and moment.shape[0] == moment.shape[1]
    assert np.isfinite(moment).all() and np.allclose(moment, moment.T)
    assert 0 < rank <= len(moment)
    eig, U = np.linalg.eigh(moment)
    assert eig[-rank] > max(0., eig[-1] * 1e-12), 'requested principal subspace has insufficient rank'
    return U[:, -rank:]


def write_results(out, result):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    assert set(result) == RESULT_KEYS
    payload = json.dumps(result, indent=2, allow_nan=False)
    with (out / 'proj.json').open('x') as f:
        f.write(payload + '\n')


def pass_specs(pairs, etas, rand, source):
    own = ('own_full', 'own_in', 'own_out')
    specs = [(name, 'add', eta, [pair]) for pair in pairs
             for name in own + (('src_mapped',) if source else ()) for eta in etas]
    specs += [(f'own_rand{seed}', 'add', 1., [pair]) for pair in pairs for seed in range(rand)]
    specs += [(name, 'clamp', 1., pairs) for name in own]
    if source:
        specs += [('src_mapped', 'clamp', eta, pairs) for eta in etas]
    return specs


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('src-base', 'rec', 'rec-edit', 'src-file', 'proxy-file', 'layers', 'out'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--src-edit')
    p.add_argument('--rec-file')
    p.add_argument('--skip-first', type=int, default=16)
    p.add_argument('--max-fit-tokens', type=int, default=400000)
    p.add_argument('--etas', default='0.5+1+2')
    p.add_argument('--rand', type=int, default=3)
    p.add_argument('--max-tok', type=int, default=8192)
    a = p.parse_args()
    assert a.skip_first >= 0 and a.max_fit_tokens > 0 and a.max_tok > 0 and a.rand >= 0
    pairs = [tuple(map(int, v.split(':'))) for v in a.layers.split('+')]
    assert pairs and all(len(v) == 2 and min(v) >= 0 for v in pairs)
    assert all(pairs[i][1] < pairs[i+1][1] for i in range(len(pairs)-1))
    etas = [float(v) for v in a.etas.split('+')]
    assert etas and len(set(etas)) == len(etas) and all(np.isfinite(v) and v > 0 for v in etas)
    assert not (Path(a.out) / 'proj.json').exists(), 'refusing to overwrite proj.json'
    return a, pairs, etas


def capture(model, seqs, idx, layers, b, pos, tm=None, hidden_states=False):
    """Capture raw layer outputs; map fitting explicitly uses apply's hidden_states."""
    import torch
    from common import collate
    ids, att, _, _ = collate(seqs, idx)
    values, handles = {}, []
    def hook_for(layer):
        def hook(module, args, output):
            assert layer not in values
            h = output[0] if isinstance(output, tuple) else output
            values[layer] = h[b, pos].float().cpu()
        return hook
    try:
        if not hidden_states:
            for layer in layers:
                handles.append(model.model.layers[layer].register_forward_hook(hook_for(layer)))
        out = model.model(input_ids=ids, attention_mask=att, use_cache=False,
                          output_hidden_states=hidden_states)
        if hidden_states:
            values = {layer: out.hidden_states[layer+1][b, pos].float().cpu() for layer in layers}
        final = None if tm is None else out.last_hidden_state[tm].to(torch.bfloat16).cpu()
    finally:
        for handle in handles:
            handle.remove()
    assert set(values) == set(layers) and all(torch.isfinite(v).all() for v in values.values())
    return values, final


def patched(model, seqs, idx, tm, b, pos, baseline, vectors, mode):
    import torch
    from common import collate
    from rdiff_limit import intervention
    handles, calls = [], {t: 0 for t in vectors}
    def hook_for(t):
        def hook(module, args, output):
            calls[t] += 1
            h = output[0] if isinstance(output, tuple) else output
            assert isinstance(h, torch.Tensor) and h.ndim == 3
            h = h.clone()
            h[b, pos] = intervention(h[b, pos].float(), baseline[t].cuda(), vectors[t], mode).to(h.dtype)
            return (h,) + output[1:] if isinstance(output, tuple) else h
        return hook
    try:
        for t in vectors:
            handles.append(model.model.layers[t].register_forward_hook(hook_for(t)))
        ids, att, _, _ = collate(seqs, idx)
        final = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[tm]
        assert all(n == 1 for n in calls.values()) and torch.isfinite(final).all()
        return final.to(torch.bfloat16).cpu()
    finally:
        for handle in handles:
            handle.remove()


def geometry_report(delta, base, R, random_bases, mapped=None, paired_index=None):
    """GPU float64 uncentred moments/eigendecomposition, one pair at a time."""
    import torch
    d, y, R = delta.cuda().double(), base.cuda().double(), R.cuda().double()
    inside = (d @ R) @ R.T
    total, base_energy = float(d.square().sum()), float(y.square().sum())
    assert len(d) > 0 and total > 0 and base_energy > 0
    result = dict(positions=len(d), mean_delta_sq=total/len(d), mean_base_sq=base_energy/len(d),
                  delta_base_ratio=total/base_energy, inside_share=float((d @ R).square().sum())/total,
                  chance=R.shape[1]/R.shape[0], random_shares={}, directions={})
    del y
    for seed, Q in enumerate(random_bases):
        result['random_shares'][str(seed)] = float((d @ Q.cuda().double()).square().sum()) / total
    for name, v in (('full', d), ('inside', inside), ('outside', d-inside)):
        eig = torch.linalg.eigvalsh(v.T @ v).cpu().numpy()
        result['directions'][name] = direction_counts(eig)
    if mapped is not None:
        m = mapped.cuda().double()
        target, target_in = d[paired_index], inside[paired_index]
        mn, dn, inn = float(m.square().sum()), float(target.square().sum()), float(target_in.square().sum())
        dot = float((m * target).sum())
        assert dn > 0 and inn > 0
        if mn == 0:   # 2026-12-03: a layer below the source edit has no source change (loop edit at layers 7, 11)
            result['source'] = dict(positions=len(m), zero_mapped_change=True)
            return result
        top = torch.argsort(target.square().sum(1), descending=True, stable=True)[:max(1, int(np.ceil(len(m)*.1)))]
        denom = m[top].norm(dim=1) * target[top].norm(dim=1)
        assert torch.all(denom > 0), 'undefined per-position cosine in top decile'
        src = dict(positions=len(m), energy_weighted_cosine=dot/np.sqrt(mn*dn),
                   inside_cosine=float((m*target_in).sum())/np.sqrt(mn*inn), scalar_a=dot/mn,
                   top_decile_positions=len(top), top_decile_mean_cosine=float(((m[top]*target[top]).sum(1)/denom).mean()),
                   principal_cosines={})
        # Both live in the map's image: use its orthonormal coordinates for PCA.
        mc, dc = m @ R, target_in @ R
        em, Um = torch.linalg.eigh(mc.T @ mc)
        ed, Ud = torch.linalg.eigh(dc.T @ dc)
        for rank in (1, 4, 16):
            # 2026-12-03: a low-rank edit (the loop edit is rank 1 to 4) has no 16-dimensional subspace: record null
            enough = rank <= R.shape[1] and float(em[-rank]) > float(em[-1])*1e-9 and float(ed[-rank]) > float(ed[-1])*1e-9
            src['principal_cosines'][str(rank)] = (principal_cosines(Um[:, -rank:].cpu().numpy(), Ud[:, -rank:].cpu().numpy())
                                                   if enough else None)
        result['source'] = src
    return result


def run(a, pairs, etas, cache_dir):
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from common import load_hf, batches, collate
    from rdiff_write import same_tokenizer, read_sequences, selected_sequences
    from rdiff_limit import proxy_partition
    from rot_common import procrustes
    from rot_xcommon import checkpoint_hash, paired_texts, align_pairs, assert_file_order, read_diff
    from stamp_file import sha256
    start = time.monotonic()
    assert torch.cuda.is_available()
    def ckpt_hash(directory):
        """checkpoint_hash, also for a folder that holds one model.safetensors AND an index naming only that file (what
        the multi-GPU trainer saves): then the hash of that file."""
        from pathlib import Path as _P
        from stamp_file import sha256
        d = _P(directory); single, index = d / 'model.safetensors', d / 'model.safetensors.index.json'
        if single.is_file() and index.is_file():
            names = set(json.loads(index.read_text())['weight_map'].values())
            assert names == {'model.safetensors'}, 'index names other shards: ' + str(sorted(names)[:3])
            return sha256(str(single))
        return checkpoint_hash(directory)
    hashes = {key: ckpt_hash(getattr(a, key)) for key in ('src_base', 'rec', 'rec_edit')}
    if a.src_edit:
        hashes['src_edit'] = ckpt_hash(a.src_edit)
    for key, directory, filename in (('src_seqs', a.src_file, 'seqs.jsonl'),
                                      ('proxy_seqs', a.proxy_file, 'seqs.jsonl'),
                                      ('proxy_labels', a.proxy_file, 'labels.npz')):
        hashes[key] = sha256(str(Path(directory)/filename))
    configs = {key: AutoConfig.from_pretrained(getattr(a, key), local_files_only=True)
               for key in ('src_base', 'rec', 'rec_edit') + (('src_edit',) if a.src_edit else ())}
    vs, vt = configs['src_base'].vocab_size, configs['rec'].vocab_size
    same_tokenizer(a.rec, a.rec_edit, vt, configs['rec_edit'].vocab_size)
    if a.src_edit:
        same_tokenizer(a.src_base, a.src_edit, vs, configs['src_edit'].vocab_size)
    seqs = read_sequences(a.src_file, vs)
    rseqs = seqs if not a.rec_file else read_sequences(a.rec_file, vt)
    assert_file_order(seqs, rseqs)
    if a.rec_file:
        hashes['rec_seqs'] = sha256(str(Path(a.rec_file)/'seqs.jsonl'))
        st, rt = [AutoTokenizer.from_pretrained(path, local_files_only=True) for path in (a.src_base, a.rec)]
    else:
        same_tokenizer(a.src_base, a.rec, vs, vt)
    proxy_seqs, lab = read_diff(a.proxy_file, vt)
    assert proxy_seqs == rseqs, 'proxy must describe the same recipient sequences'
    parts = proxy_partition(a, hashes, proxy_seqs, lab)
    cal_parts = {split: {name: parts[name][parity::2] for name in ('loop', 'random')}
                 for split, parity in (('FIT', 0), ('HELD', 1))}
    assert all(cal_parts[split][name] for split in cal_parts for name in ('loop', 'random'))
    pick = parts['loop'] + parts['random']
    sub, rsub = [seqs[i] for i in pick], [rseqs[i] for i in pick]
    def positions(i, n):
        if a.rec_file:
            _, _, sb, rb = paired_texts(st, rt, seqs[i][0], rseqs[i][0])
            sp, rp = align_pairs(sb, rb, a.skip_first)
            take = (sp < n) & (rp >= a.skip_first)
            return sp[take], rp[take]
        return (np.arange(min(a.skip_first, n), n, dtype=np.int64),)*2
    def paired_batch(indices, limits):
        bi, si, ri = [], [], []
        for b, (i, n) in enumerate(zip(indices, limits)):
            sp, rp = positions(i, n)
            bi.extend([b]*len(sp)); si.extend(sp); ri.extend(rp)
        return [torch.tensor(v, device='cuda', dtype=torch.long) for v in (bi, si, ri)]
    indices, offset = selected_sequences(seqs, a.max_fit_tokens)
    fsub, frsub = [seqs[i] for i in indices], [rseqs[i] for i in indices]
    def groups_for(ss, rr):
        return batches([(range(max(len(s[0]), len(r[0]))),) for s, r in zip(ss, rr)], a.max_tok, 0, shuffle=False)
    fit_groups, groups = groups_for(fsub, frsub), groups_for(sub, rsub)
    fit_meta = []
    for idx in fit_groups:
        b, sp, rp = paired_batch([int(indices[q]) for q in idx], [int(offset[q+1]-offset[q]) for q in idx])
        if len(b):
            fit_meta.append((idx, b.cpu(), sp.cpu(), rp.cpu()))
    assert fit_meta, 'empty map fit'
    specs = pass_specs(pairs, etas, a.rand, bool(a.src_edit))
    count = dict(map_forward_calls=2*len(fit_meta), base_sweeps=1, own_delta_sweeps=1,
                 source_sweeps=2 if a.src_edit else 0, scored_sweeps=1+len(specs), batches=len(groups),
                 forward_calls=2*len(fit_meta)+(3+2*bool(a.src_edit)+len(specs))*len(groups))
    print('pass_count', json.dumps(count), flush=True)
    actual_calls = 0
    cache = Path(cache_dir)
    def save(name, value):
        torch.save(value, cache / (name+'.pt'))
    def read(name):
        return torch.load(cache / (name+'.pt'), map_location='cpu', weights_only=True)
    def release():
        gc.collect()
        torch.cuda.empty_cache()
    sl, tl = sorted({s for s, _ in pairs}), [t for _, t in pairs]
    model = load_hf(a.src_base, torch.bfloat16)
    source_type = type(model)
    source_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    assert all(s < len(model.model.layers) for s in sl)
    for j, (idx, b, sp, rp) in enumerate(fit_meta):
        values, _ = capture(model, fsub, idx, sl, b.cuda(), sp.cuda())  # 2026-12-03: raw layer outputs everywhere (hidden_states' last entry is after the final norm)
        save(f'fit{j}', values); actual_calls += 1
    # Batch metadata distinguishes all recipient positions from aligned source ones.
    metas = []
    for j, idx in enumerate(groups):
        b, sp, rp = paired_batch([pick[q] for q in idx], [len(sub[q][0]) for q in idx])
        bi, ri, row = [], [], []
        for bn, q in enumerate(idx):
            n, first = len(rsub[q][0]), rsub[q][1]-1
            pos = list(range(min(a.skip_first, n), n))
            bi.extend([bn]*len(pos)); ri.extend(pos)
            row.extend(range(int(lab['offset'][pick[q]])+max(0, a.skip_first-first), int(lab['offset'][pick[q]+1])))
        lookup = {(bn, p): k for k, (bn, p) in enumerate(zip(bi, ri))}
        paired_index = torch.tensor([lookup[bn, p] for bn, p in zip(b.tolist(), rp.tolist())], dtype=torch.long)
        _, _, tm, _ = collate(rsub, idx)
        tm[:, :a.skip_first] = False
        assert int(tm.sum()) == len(row)
        meta = dict(idx=idx, b=torch.tensor(bi, dtype=torch.long), rp=torch.tensor(ri, dtype=torch.long),
                    sb=b.cpu(), sp=sp.cpu(), paired_index=paired_index, tm=tm.cpu(), rows=np.asarray(row, dtype=np.int64))
        metas.append(meta)
        if a.src_edit:
            values, _ = capture(model, sub, idx, sl, b, sp)  # 2026-12-03: raw layer outputs everywhere (hidden_states' last entry is after the final norm)
            save(f'src{j}', values); actual_calls += 1
    del model
    release()
    if a.src_edit:
        model = load_hf(a.src_edit, torch.bfloat16)
        assert type(model) is source_type, 'source architectures differ'
        assert {k: tuple(v.shape) for k,v in model.state_dict().items()} == source_shapes, 'source tensor shapes differ'
        for j, meta in enumerate(metas):
            values, _ = capture(model, sub, meta['idx'], sl, meta['sb'].cuda(), meta['sp'].cuda())  # 2026-12-03: raw layer outputs everywhere (hidden_states' last entry is after the final norm)
            before = read(f'src{j}')
            save(f'src{j}', {s: values[s]-before[s] for s in sl}); actual_calls += 1
        del model
        release()
    # Cache the changed recipient first, then keep only its readout on CPU.
    model = load_hf(a.rec_edit, torch.bfloat16)
    rec_type = type(model)
    rec_shapes = {k: tuple(v.shape) for k,v in model.state_dict().items()}
    assert all(t < len(model.model.layers) for t in tl)
    own_head = model.lm_head.weight.detach().cpu().clone()
    own_hidden = []
    for j, meta in enumerate(metas):
        values, _ = capture(model, rsub, meta['idx'], tl, meta['b'].cuda(), meta['rp'].cuda())
        save(f'own{j}', values); actual_calls += 1
        # The reference score is a separate, strictly hook-free checkpoint pass.
        ids, att, _, _ = collate(rsub, meta['idx'])
        final = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        own_hidden.append(final[meta['tm'].cuda()].to(torch.bfloat16).cpu())
        del final
        actual_calls += 1
    del model
    release()
    model = load_hf(a.rec, torch.bfloat16)
    assert type(model) is rec_type, 'recipient architectures differ'
    assert {k: tuple(v.shape) for k,v in model.state_dict().items()} == rec_shapes, 'recipient tensor shapes differ'
    stats = {}
    for j, (idx, b, sp, rp) in enumerate(fit_meta):
        ys, _ = capture(model, frsub, idx, tl, b.cuda(), rp.cuda())  # 2026-12-03: raw layer outputs everywhere (hidden_states' last entry is after the final norm)
        xs = read(f'fit{j}'); actual_calls += 1
        for s,t in pairs:
            x, y = xs[s].cuda().double(), ys[t].cuda().double()
            ds, dt = x.shape[1], y.shape[1]
            assert dt > ds and len(x) == len(y)
            if (s,t) not in stats:
                stats[s,t] = [0, torch.zeros(ds, device='cuda', dtype=torch.float64), torch.zeros(dt, device='cuda', dtype=torch.float64),
                              torch.zeros(dt, ds, device='cuda', dtype=torch.float64), 0., 0.]
            acc = stats[s,t]
            acc[0] += len(x); acc[1] += x.sum(0); acc[2] += y.sum(0); acc[3].addmm_(y.T, x)
            acc[4] += float(x.square().sum()); acc[5] += float(y.square().sum())
        (cache / f'fit{j}.pt').unlink()
    maps, reports = {}, {}
    for pair, (n,sx,sy,yx,xx,yy) in stats.items():
        R,k,_,_ = procrustes(n,sx,sy,yx,xx,yy)
        k = float(k)
        assert np.isfinite(k) and k > 0
        ex,ey = xx-float(sx.square().sum())/n, yy-float(sy.square().sum())/n
        err = ey+k*k*ex-2*k*float((R*(yx-torch.outer(sy,sx)/n)).sum())
        maps[pair] = (R.float().cpu(), k)
        reports['%d:%d' % pair] = dict(procrustes_r2=1-err/ey, scale=k, fit_tokens=n)
        print('map', pair, reports['%d:%d' % pair], flush=True)
    del stats, acc, x, y, xs, ys, sx, sy, yx, R
    hb_list = []
    for j, meta in enumerate(metas):
        values, final = capture(model, rsub, meta['idx'], tl, meta['b'].cuda(), meta['rp'].cuda(), meta['tm'].cuda())
        own = read(f'own{j}')
        save(f'base{j}', values)
        save(f'delta{j}', {t: own[t]-values[t] for t in tl})
        (cache / f'own{j}.pt').unlink()
        hb_list.append(final); actual_calls += 1
    # Geometry is evaluated with no large checkpoint competing for GPU memory.
    del model
    release()
    random_bases, geometry = {}, {}
    for s,t in pairs:
        R,k = maps[s,t]
        ds,dt = R.shape[1], R.shape[0]
        random_bases[s,t] = []
        for seed in range(a.rand):
            gen = torch.Generator(device='cuda').manual_seed(seed)
            Q = torch.linalg.qr(torch.randn(dt, ds, generator=gen, device='cuda', dtype=torch.float64), mode='reduced')[0]
            random_bases[s,t].append(Q.float().cpu())
        delta = torch.cat([read(f'delta{j}')[t] for j in range(len(metas))])
        base = torch.cat([read(f'base{j}')[t] for j in range(len(metas))])
        mapped, pi = None, None
        if a.src_edit:
            mapped = torch.cat([read(f'src{j}')[s] for j in range(len(metas))]) @ R.T * k
            offsets = np.r_[0, np.cumsum([len(meta['b']) for meta in metas])]
            pi = torch.cat([meta['paired_index']+int(offsets[j]) for j,meta in enumerate(metas)]).cuda()
        geometry[f'{s}:{t}'] = geometry_report(delta, base, R, random_bases[s,t], mapped, pi)
        print('geometry', s,t, json.dumps(geometry[f'{s}:{t}']), flush=True)
        del delta, base, mapped, pi
    release()
    model = load_hf(a.rec, torch.bfloat16)
    from rot_proxy import metrics
    if vt != 248320:
        from rot_xproxy import metrics
    rows = np.concatenate([meta['rows'] for meta in metas])
    assert len(np.unique(rows)) == len(rows)
    off = lab['offset']
    loop_rows = np.concatenate([np.arange(off[i],off[i+1]) for i in parts['loop']])
    split_rows = {split: np.concatenate([np.arange(off[i],off[i+1]) for name in ('loop','random')
                                        for i in cal_parts[split][name]]) for split in cal_parts}
    hb = torch.cat(hb_list).cuda()
    del hb_list
    levels = []
    def record(name, mode, eta, active, he, head):
        met = {}
        for split in ('all', 'FIT', 'HELD'):
            mask = np.ones(len(rows), dtype=bool) if split == 'all' else np.isin(rows, split_rows[split])
            take = torch.as_tensor(mask, device='cuda')
            met[split] = metrics(hb[take], model.lm_head.weight, he[take], head, rows[mask], lab, loop_rows)
        levels.append(dict(name=name, mode=mode, eta=eta, pairs=[list(v) for v in active], metrics=met))
        print(name, mode, eta, active, ' '.join(f'{split}: loop={m["loop"]["reduction"]:.6g} random={m["random"]["reduction"]:.6g} '
              f'KL_loop={m["loop"]["kl_edit_base"]:.6g} KL_random={m["random"]["kl_edit_base"]:.6g}' for split,m in met.items()), flush=True)
    he, head = torch.cat(own_hidden).cuda(), own_head.cuda()
    record('own', 'checkpoint', 1., [], he, head)
    del own_hidden, own_head, he, head
    for name, mode, eta, active in specs:
        hidden_list = []
        for j, meta in enumerate(metas):
            baseline, delta = read(f'base{j}'), read(f'delta{j}')
            vectors = {}
            for s,t in active:
                R,k = maps[s,t]
                R = R.cuda()
                d = delta[t].cuda()
                if name == 'src_mapped':
                    v = read(f'src{j}')[s].cuda() @ R.T * k
                elif name == 'own_full':
                    v = d
                elif name in ('own_in', 'own_out'):
                    inside = (d @ R) @ R.T
                    v = inside if name == 'own_in' else d-inside
                else:
                    assert name.startswith('own_rand')
                    Q = random_bases[s,t][int(name[len('own_rand'):])].cuda()
                    v = (d @ Q) @ Q.T
                vectors[t] = eta*v
            b, rp = meta['b'].cuda(), meta['rp'].cuda()
            if name == 'src_mapped':
                pi = meta['paired_index']
                b,rp = b[pi],rp[pi]
                baseline = {t: v[pi] for t,v in baseline.items()}
            hidden_list.append(patched(model, rsub, meta['idx'], meta['tm'].cuda(), b, rp, baseline, vectors, mode))
            actual_calls += 1
        he = torch.cat(hidden_list).cuda()
        record(name, mode, eta, active, he, model.lm_head.weight)
        del he, hidden_list
    assert actual_calls == count['forward_calls'], (actual_calls, count)
    count['actual_forward_calls'] = actual_calls
    return dict(args=vars(a), sha256=hashes, pairs=reports, geometry=geometry, levels=levels,
                partition=parts, calibration_partition=cal_parts, pass_count=count, seconds=time.monotonic()-start)


def main():
    a,pairs,etas = parse_args()
    import torch
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), tempfile.TemporaryDirectory(prefix='proj_cache_', dir=out) as cache:
        result = run(a,pairs,etas,cache)
    write_results(out,result)


if __name__ == '__main__':
    main()
