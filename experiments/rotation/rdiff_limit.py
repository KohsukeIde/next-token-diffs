"""Measure residual transport, then calibrate it through recipient slot responses.

Responses are streamed one micro-batch at a time into float64 normal equations.
Temporary CPU batch caches avoid retaining all candidate responses or repeatedly
running the source models; caches are removed on exit. No weights are changed.
"""
import argparse
import json
import time
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np

BASIS_KEYS = ('plain', 'matched', 'matched_diag', 'matched_scale')
RESULT_KEYS = {'args', 'sha256', 'pairs', 'levels', 'solutions', 'geometry',
               'partition', 'calibration_partition', 'pass_count', 'seconds'}


def center_slots(values, weights):
    values, weights = np.asarray(values, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    assert values.shape[:2] == weights.shape and weights.ndim == 2
    assert np.isfinite(weights).all() and np.all(weights >= 0)
    assert np.all(np.isclose(weights.sum(1), 1) | (weights.sum(1) == 0))
    w = weights[(...,) + (None,) * (values.ndim - 2)]
    clean = np.where(w > 0, values, 0.)
    assert np.isfinite(clean).all()
    return np.where(w > 0, clean - (w * clean).sum(1, keepdims=True), 0.)


def slot_weights(base_logp, delta, valid):
    base_logp, delta = np.asarray(base_logp, dtype=np.float64), np.asarray(delta, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    assert base_logp.shape == delta.shape == valid.shape and valid.ndim == 2
    assert np.isfinite(base_logp[valid]).all() and np.isfinite(delta[valid]).all()
    logits = np.where(valid, base_logp + delta, -np.inf)
    maximum = np.max(logits, axis=1, keepdims=True)
    maximum[~valid.any(1)] = 0
    w = np.exp(logits - maximum)
    denom = w.sum(1, keepdims=True)
    return w / np.where(denom > 0, denom, 1.)


class NormalEquations:
    """Uncentred weighted regression of already slot-centred responses."""
    def __init__(self, size):
        assert size > 0
        self.G = np.zeros((size, size), dtype=np.float64)
        self.b = np.zeros(size, dtype=np.float64)
        self.yy = 0.
        self.positions = 0

    def add(self, response, target, weights):
        response = np.asarray(response, dtype=np.float64)
        target, weights = np.asarray(target, dtype=np.float64), np.asarray(weights, dtype=np.float64)
        assert response.shape == target.shape + (len(self.b),) and target.shape == weights.shape
        assert np.isfinite(response).all() and np.isfinite(target).all() and np.isfinite(weights).all()
        assert np.all(weights >= 0)
        x, y, w = response.reshape(-1, len(self.b)), target.ravel(), weights.ravel()
        self.G += x.T @ (w[:, None] * x)
        self.b += x.T @ (w * y)
        self.yy += float(w @ (y * y))
        self.positions += len(target)

    def merge(self, other):
        assert self.G.shape == other.G.shape
        self.G += other.G; self.b += other.b; self.yy += other.yy
        self.positions += other.positions
        return self

    def explained(self, coef):
        coef = np.asarray(coef, dtype=np.float64).ravel()
        assert coef.shape == self.b.shape and self.yy > 0 and self.positions > 0
        error = self.yy - 2 * coef @ self.b + coef @ self.G @ coef
        assert error >= -1e-7 * max(1., self.yy)
        return float(1 - error / self.yy)


def constraint_matrix(kind, pairs, rank, cand):
    assert pairs > 0 and 0 < rank <= cand and kind in ('full', 'diag', 'scale')
    size = pairs * rank * cand
    if kind == 'full':
        return np.eye(size)
    columns = pairs * rank if kind == 'diag' else pairs
    T = np.zeros((size, columns))
    for p in range(pairs):
        for j in range(rank):
            T[(p * rank + j) * cand + j, p * rank + j if kind == 'diag' else p] = 1
    return T


def solve_calibration(stats, pairs, rank, cand, ridge):
    assert np.isfinite(ridge) and ridge >= 0 and len(stats.b) == pairs * rank * cand
    identity = np.tile(np.eye(rank, cand)[None], (pairs, 1, 1))
    result = {'identity': identity}
    for kind in ('scale', 'diag', 'full'):
        T = constraint_matrix(kind, pairs, rank, cand)
        # 2026-12-03 (agy review): the ridge is set once on the full Gram matrix and then constrained, so the three
        # solutions minimise the same penalised objective and a vanishing diagonal response cannot stop the job
        assert np.trace(stats.G) > 0
        G_reg = stats.G + (ridge * np.trace(stats.G) / len(stats.b)) * np.eye(len(stats.b))
        coef = np.linalg.lstsq(T.T @ G_reg @ T, T.T @ stats.b, rcond=None)[0]
        assert np.isfinite(coef).all()
        result[kind] = (T @ coef).reshape(pairs, rank, cand)
    return result


def intervention(current, base, vector, mode):
    """Works with NumPy arrays and torch tensors; only paired rows are supplied."""
    assert mode in ('add', 'clamp') and current.shape == base.shape == vector.shape
    return (current if mode == 'add' else base) + vector


def write_results(out, result, bases, pairs):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'limit.json').exists() and not (out / 'basis.npz').exists()
    assert set(result) == RESULT_KEYS
    expected = {f'{key}_{s}_{t}' for s, t in pairs for key in BASIS_KEYS}
    assert set(bases) == expected
    arrays = {}
    for s, t in pairs:
        shape = bases[f'plain_{s}_{t}'].shape
        assert len(shape) == 2 and min(shape) > 0
        for key in BASIS_KEYS:
            B = np.asarray(bases[f'{key}_{s}_{t}'], dtype=np.float32)
            assert B.shape == shape and np.isfinite(B).all()
            arrays[f'{key}_{s}_{t}'] = B
    arrays['pairs'] = np.asarray(pairs, dtype=np.int64)
    assert arrays['pairs'].shape == (len(pairs), 2)
    # Validate JSON before creating either result file.
    payload = json.dumps(result, indent=2, allow_nan=False)
    with (out / 'basis.npz').open('xb') as f:
        np.savez(f, **arrays)
    with (out / 'limit.json').open('x') as f:
        f.write(payload)


def proxy_partition(a, hashes, seqs, lab):
    from rot_common import partition
    from rot_adt import validate_partition
    from stamp_file import sha256
    candidates = list(dict.fromkeys([Path(a.rec).resolve() / 'rot.json',
                                     Path(a.proxy_file).resolve() / 'rot.json']))
    existing = [path for path in candidates if path.is_file()]
    assert len(existing) <= 1, 'ambiguous rot.json partition'
    if existing:
        meta = json.loads(existing[0].read_text())
        assert meta['sha256']['rec'] == hashes['rec']
        assert meta['sha256']['seqs'] == hashes['proxy_seqs'] and meta['sha256']['labels'] == hashes['proxy_labels']
        parts = meta['partition']
        hashes['proxy_rot_json'] = sha256(str(existing[0]))
    else:
        defaults = SimpleNamespace(skip_first=16, max_fit_tokens=400000, n_loop=12, n_rand=8)
        parts = partition(len(seqs), lab['offset'], lab['strong'], [len(s[0]) for s in seqs], defaults)
    validate_partition(parts, len(seqs))
    return parts


def main():
    import torch
    with torch.no_grad():
        run()


def run():
    import torch
    from common import load_hf, batches, collate
    from rdiff_write import same_tokenizer, read_sequences, selected_sequences
    from rot_common import procrustes
    from rot_xcommon import checkpoint_hash, paired_texts, align_pairs, assert_file_order, read_diff
    from stamp_file import sha256
    start_time = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('src-base', 'src-edit', 'rec', 'rdiff', 'src-file', 'map', 'rank', 'cand', 'proxy-file', 'out'):
        p.add_argument('--' + key, required=True, type=int if key in ('rank', 'cand') else str)
    p.add_argument('--rec-file')
    p.add_argument('--skip-first', type=int, default=16)
    p.add_argument('--eps', type=float, default=1.)
    p.add_argument('--ridge', type=float, default=1e-3)
    p.add_argument('--max-tok', type=int, default=8192)
    p.add_argument('--self', action='store_true')
    a = p.parse_args()
    assert torch.cuda.is_available() and a.max_tok > 0 and 0 < a.rank <= a.cand and a.skip_first >= 0
    assert np.isfinite(a.eps) and a.eps > 0 and np.isfinite(a.ridge) and a.ridge >= 0
    pairs = [tuple(map(int, v.split(':'))) for v in a.map.split('+')]
    assert pairs and all(len(v) == 2 and min(v) >= 0 for v in pairs)
    assert all(pairs[i][1] < pairs[i+1][1] for i in range(len(pairs)-1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'limit.json').exists() and not (out / 'basis.npz').exists()
    rd = Path(a.rdiff)
    metadata = json.loads((rd / 'rdiff.json').read_text())
    hashes = dict(src_base=checkpoint_hash(a.src_base), source_edit=checkpoint_hash(a.src_edit),
                  rec=checkpoint_hash(a.rec), rdiff=sha256(str(rd / 'rdiff.npz')),
                  rdiff_json=sha256(str(rd / 'rdiff.json')),
                  src_seqs=sha256(str(Path(a.src_file) / 'seqs.jsonl')),
                  proxy_seqs=sha256(str(Path(a.proxy_file) / 'seqs.jsonl')),
                  proxy_labels=sha256(str(Path(a.proxy_file) / 'labels.npz')))
    for key, stored in (('src_base', 'base'), ('source_edit', 'edit'), ('src_seqs', 'seqs'), ('rdiff', 'rdiff')):
        assert hashes[key] == metadata['sha256'][stored], key
    if a.self:
        assert hashes['rec'] == hashes['src_base'] and all(s == t for s, t in pairs)
    src, edit, rec = [load_hf(path, torch.bfloat16) for path in (a.src_base, a.src_edit, a.rec)]
    same_tokenizer(a.src_base, a.src_edit, src.lm_head.weight.shape[0], edit.lm_head.weight.shape[0])
    assert len(src.model.layers) == len(edit.model.layers)
    seqs = read_sequences(a.src_file, src.lm_head.weight.shape[0])
    rseqs = seqs if a.rec_file is None else read_sequences(a.rec_file, rec.lm_head.weight.shape[0])
    assert_file_order(seqs, rseqs)
    assert all(0 <= v < rec.lm_head.weight.shape[0] for seq in rseqs for v in seq[0])
    if a.rec_file:
        from transformers import AutoTokenizer
        st = AutoTokenizer.from_pretrained(a.src_base, local_files_only=True)
        rt = AutoTokenizer.from_pretrained(a.rec, local_files_only=True)
        hashes['rec_seqs'] = sha256(str(Path(a.rec_file) / 'seqs.jsonl'))
    else:
        same_tokenizer(a.src_base, a.rec, src.lm_head.weight.shape[0], rec.lm_head.weight.shape[0])
    with np.load(rd / 'rdiff.npz', allow_pickle=False) as z:
        data = {key: z[key] for key in z.files}
    indices, offset = data['seq_index'], data['offset']
    expected_indices, expected_offset = selected_sequences(seqs, metadata['args']['max_tokens'])
    assert indices.dtype == offset.dtype == np.int64
    assert np.array_equal(indices, expected_indices) and np.array_equal(offset, expected_offset)
    assert set(data) == {'layers', 'seq_index', 'offset'} | {f'{k}_{s}' for s in data['layers'] for k in ('U', 'eig', 'gamma')}
    fit = [j for j in range(len(indices)) if j % 10 != 9]
    held = [j for j in range(len(indices)) if j % 10 == 9]
    assert fit and held, 'at least ten recorded sequences required'

    def layer_states(model, ids, att, layers):
        """The residual stream after each requested layer, read from the layers' own outputs. 2026-12-03 (agy review):
        hidden_states' last entry is taken after the model's final norm, while the interventions act on the layer
        output; for every other layer the two are the same tensor."""
        box, handles = {}, []
        def cap(l):
            def hook(module, args, output):
                assert l not in box
                box[l] = output[0] if isinstance(output, tuple) else output
            return hook
        try:
            for l in set(layers):
                handles.append(model.model.layers[l].register_forward_hook(cap(l)))
            model.model(input_ids=ids, attention_mask=att, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        assert set(box) == set(layers)
        return box

    def positions(i, n):
        if a.rec_file:
            _, _, sb, rb = paired_texts(st, rt, seqs[i][0], rseqs[i][0])
            sp, rp = align_pairs(sb, rb, a.skip_first)
            return sp[sp < n], rp[sp < n]
        return (np.arange(min(a.skip_first, n), n),) * 2

    aligned = {j: positions(int(i), int(offset[j+1]-offset[j])) for j, i in enumerate(indices)}
    proxy_seqs, lab = read_diff(a.proxy_file, rec.lm_head.weight.shape[0])
    assert proxy_seqs == rseqs, 'proxy must describe the same edit sequences in recipient coordinates'
    parts = proxy_partition(a, hashes, proxy_seqs, lab)
    cal_parts = {split: {name: parts[name][parity::2] for name in ('loop', 'random')}
                 for split, parity in (('FIT', 0), ('HELD', 1))}
    assert all(cal_parts[split][name] for split in cal_parts for name in ('loop', 'random'))
    pick = parts['loop'] + parts['random']
    sub = [seqs[i] for i in pick]
    rsub = [proxy_seqs[i] for i in pick]
    sizes = [(range(max(len(s[0]), len(r[0]))),) for s, r in zip(sub, rsub)]
    groups = batches(sizes, a.max_tok, 0, shuffle=False)
    fit_sub = [seqs[indices[j]] for j in fit]
    fit_rsub = [rseqs[indices[j]] for j in fit]
    fit_sizes = [(range(max(len(s[0]), len(r[0]))),) for s, r in zip(fit_sub, fit_rsub)]
    fit_groups = batches(fit_sizes, a.max_tok, 0, shuffle=False)
    active_fit_groups = sum(any(len(aligned[fit[q]][0]) for q in idx) for idx in fit_groups)
    response_passes = len(pairs) * a.rank * a.cand
    scored_passes = 10 + len(pairs)
    pass_count = dict(response_sweeps=response_passes, scored_sweeps=scored_passes,
                      base_sweeps=1, source_sweeps=2, batches=len(groups),
                      map_forward_calls=2 * len(pairs) * active_fit_groups,
                      forward_calls=(response_passes + scored_passes + 3) * len(groups)
                                    + 2 * len(pairs) * active_fit_groups)
    print('pass_count', json.dumps(pass_count), flush=True)
    maps, reports, bases_u = {}, {}, {}
    for s, t in pairs:
        assert s in data['layers'] and s < len(src.model.layers) and t < len(rec.model.layers)
        U = torch.as_tensor(data[f'U_{s}'], dtype=torch.float64, device='cuda')
        ds, dt = U.shape[0], rec.model.layers[t].mlp.down_proj.weight.shape[0]
        assert ds == src.model.layers[s].mlp.down_proj.weight.shape[0] and dt >= ds
        assert a.cand <= U.shape[1] and torch.isfinite(U).all()
        assert torch.allclose(U.T @ U, torch.eye(U.shape[1], device='cuda', dtype=U.dtype), atol=1e-5)
        g, eig = data[f'gamma_{s}'], data[f'eig_{s}']
        assert g.shape == (offset[-1], U.shape[1]) and g.dtype == np.float16 and np.isfinite(g).all()
        assert eig.shape == (U.shape[1],) and np.isfinite(eig).all()
        assert np.all(eig >= 0) and np.all(np.diff(eig) <= 0)
        sx, sy = torch.zeros(ds, device='cuda', dtype=torch.float64), torch.zeros(dt, device='cuda', dtype=torch.float64)
        yx = torch.zeros(dt, ds, device='cuda', dtype=torch.float64)
        n, xx, yy = 0, 0., 0.
        for idx in fit_groups:
            bi, si, ri = [], [], []
            for b, q in enumerate(idx):
                sp, rp = aligned[fit[q]]
                bi.extend([b] * len(sp)); si.extend(sp); ri.extend(rp)
            if not bi:
                continue
            b, sp, rp = [torch.tensor(v, device='cuda', dtype=torch.long) for v in (bi, si, ri)]
            ids, att, _, _ = collate(fit_sub, idx)
            x = layer_states(src, ids, att, [s])[s][b, sp].double()
            ids, att, _, _ = collate(fit_rsub, idx)
            y = layer_states(rec, ids, att, [t])[t][b, rp].double()
            n += len(x); sx += x.sum(0); sy += y.sum(0)
            xx += float(x.square().sum()); yy += float(y.square().sum()); yx.addmm_(y.T, x)
        R, k, _, _ = procrustes(n, sx, sy, yx, xx, yy)
        if a.self:
            R, k = torch.eye(ds, device='cuda', dtype=torch.float64), 1.
        k = float(k)
        assert np.isfinite(k) and k > 0
        ex, ey = xx - float(sx.square().sum()) / n, yy - float(sy.square().sum()) / n
        err = ey + k*k*ex - 2*k*float((R * (yx - torch.outer(sy, sx)/n)).sum())
        maps[s, t] = (k * R, k * R @ U[:, :a.cand])
        bases_u[s] = U[:, :a.cand]
        reports[f'{s}:{t}'] = dict(procrustes_r2=1-err/ey, scale=k, fit_tokens=n)
        print('map', s, t, reports[f'{s}:{t}'], flush=True)
    del data, sx, sy, yx, R, U, x, y
    from rot_proxy import metrics
    if rec.lm_head.weight.shape[0] != 248320:
        from rot_xproxy import metrics
    size = len(pairs) * a.rank * a.cand
    stats = {split: {name: NormalEquations(size) for name in ('loop', 'random')} for split in cal_parts}
    off = lab['offset']
    loop_rows = np.concatenate([np.arange(off[i], off[i+1]) for i in parts['loop']])
    split_rows = {split: np.concatenate([np.arange(off[i], off[i+1]) for name in ('loop', 'random')
                                        for i in cal_parts[split][name]]) for split in cal_parts}

    def slot_logp(h, rows):
        result = []
        for j in range(0, len(rows), 256):
            # 2026-12-03 (agy review): the product in float32; bfloat16 logits step by 0.06-0.25 and the responses are
            # differences of them
            hf = h[j:j+256].float()
            logits = torch.cat([hf @ rec.lm_head.weight[v:v+32768].float().T
                                for v in range(0, rec.lm_head.weight.shape[0], 32768)], dim=1).log_softmax(-1)
            slots = torch.as_tensor(lab['ids'][rows[j:j+256]].astype(np.int64), device='cuda')
            result.append(logits.gather(1, slots.clamp_min(0)).double().cpu().numpy())
        return np.concatenate(result)

    def hooked(ids, att, tm, b, rp, baseline, vectors, mode):
        handles = []
        calls = {t: 0 for t in vectors}
        def make_hook(t):
            def hook(module, args, output):
                calls[t] += 1
                h = output[0] if isinstance(output, tuple) else output
                assert isinstance(h, torch.Tensor) and h.ndim == 3
                h = h.clone()
                h[b, rp] = intervention(h[b, rp].double(), baseline[t].double(), vectors[t], mode).to(h.dtype)
                return (h,) + output[1:] if isinstance(output, tuple) else h
            return hook
        try:
            for t in vectors:
                handles.append(rec.model.layers[t].register_forward_hook(make_hook(t)))
            h = rec.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[tm].to(torch.bfloat16)
            assert all(v == 1 for v in calls.values())
            return h
        finally:
            for handle in handles:
                handle.remove()

    # The baseline hook captures the actual layer output (including the final layer,
    # whose hidden_states entry may already have the model's final norm applied).
    with tempfile.TemporaryDirectory(prefix='limit_cache_', dir=out) as cache_dir:
        cache_paths, hb_list, row_list = [], [], []
        for batch_number, idx in enumerate(groups):
            bi, si, ri = [], [], []
            for b, q in enumerate(idx):
                sp, rp = positions(pick[q], len(sub[q][0]))
                bi.extend([b] * len(sp)); si.extend(sp); ri.extend(rp)
            b, sp, rp = [torch.tensor(v, device='cuda', dtype=torch.long) for v in (bi, si, ri)]
            ids, att, _, _ = collate(sub, idx)
            hb_s = layer_states(src, ids, att, list(bases_u))
            he_s = layer_states(edit, ids, att, list(bases_u))
            delta = {s: he_s[s][b, sp].double() - hb_s[s][b, sp].double() for s in bases_u}
            del hb_s, he_s
            gamma = {s: delta[s] @ bases_u[s] for s in bases_u}
            ids, att, tm, _ = collate(rsub, idx)
            baseline, handles = {}, []
            def capture(t):
                def hook(module, args, output):
                    h = output[0] if isinstance(output, tuple) else output
                    assert t not in baseline
                    baseline[t] = h[b, rp].detach().double().clone()
                return hook
            try:
                for _, t in pairs:
                    handles.append(rec.model.layers[t].register_forward_hook(capture(t)))
                hb = rec.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[tm].to(torch.bfloat16)
            finally:
                for handle in handles:
                    handle.remove()
            rows = np.concatenate([np.arange(off[pick[q]], off[pick[q]+1]) for q in idx])
            assert len(rows) == len(hb) and set(baseline) == {t for _, t in pairs}
            lp = slot_logp(hb, rows)
            weights = slot_weights(lp, lab['d'][rows], lab['ids'][rows] >= 0)
            target = center_slots(lab['d'][rows], weights)
            response = np.empty(weights.shape + (size,), dtype=np.float64)
            column = 0
            for s, t in pairs:
                _, W = maps[s, t]
                for j in range(a.rank):
                    for c in range(a.cand):
                        vec = a.eps * gamma[s][:, j, None] * W[:, c][None]
                        he = hooked(ids, att, tm, b, rp, baseline, {t: vec}, 'add')
                        response[:, :, column] = (slot_logp(he, rows) - lp) / a.eps
                        column += 1
            response = center_slots(response, weights)
            for split in stats:
                for name in stats[split]:
                    mask = np.isin(rows, split_rows[split]) & (np.isin(rows, loop_rows) if name == 'loop' else ~np.isin(rows, loop_rows))
                    stats[split][name].add(response[mask], target[mask], weights[mask])
            path = Path(cache_dir) / f'{batch_number}.pt'
            torch.save(dict(idx=idx, b=b.cpu(), rp=rp.cpu(), delta={s: v.cpu() for s, v in delta.items()},
                            gamma={s: v.cpu() for s, v in gamma.items()}, baseline={t: v.cpu() for t, v in baseline.items()}), path)
            cache_paths.append(path); hb_list.append(hb.cpu()); row_list.append(rows)
            del response, he, hb, delta, gamma, baseline
            print('calibration batch', batch_number + 1, '/', len(groups), flush=True)
        for split in stats:
            stats[split]['together'] = NormalEquations(size).merge(stats[split]['loop']).merge(stats[split]['random'])
        # All source deltas are now cached; scoring needs only the recipient.
        del src, edit
        torch.cuda.empty_cache()
        solutions = solve_calibration(stats['FIT']['together'], len(pairs), a.rank, a.cand, a.ridge)
        solution_reports = {}
        bases, geometry, device_bases = {}, {}, {}
        for kind, A in solutions.items():
            shares = {split: {name: st.explained(A) for name, st in groups_.items()} for split, groups_ in stats.items()}
            solution_reports[kind] = dict(A={f'{s}:{t}': A[p].tolist() for p, (s, t) in enumerate(pairs)}, explained_share=shares)
            print('calibration', kind, json.dumps(shares), flush=True)
            key = {'identity': 'plain', 'full': 'matched', 'diag': 'matched_diag', 'scale': 'matched_scale'}[kind]
            for p, (s, t) in enumerate(pairs):
                W = maps[s, t][1]
                B = W @ torch.as_tensor(A[p].T, device='cuda')
                plain = W[:, :a.rank]
                denom = B.norm(dim=0) * plain.norm(dim=0)
                # 2026-12-03 (agy review): a component without response gets a zero column; record null, do not stop
                geometry[f'{key}_{s}_{t}'] = dict(cosine=[float((B[:, j] @ plain[:, j]) / denom[j]) if float(denom[j]) > 0 else None
                                                        for j in range(a.rank)],
                                                frobenius_ratio=float(B.norm() / plain.norm()))
                bases[f'{key}_{s}_{t}'] = B.cpu().numpy().astype(np.float32)
                # Score the exact float32 basis exported for the later weight write.
                device_bases[key, s, t] = torch.as_tensor(bases[f'{key}_{s}_{t}'], device='cuda').double()
        specs = [(key, mode, pairs) for key in ('full', 'rank', 'matched', 'matched_diag', 'matched_scale') for mode in ('add', 'clamp')]
        specs += [(f'full_{s}_{t}', 'add', [(s, t)]) for s, t in pairs]
        hb, rows = torch.cat(hb_list).cuda(), np.concatenate(row_list)
        del hb_list, row_list
        assert len(np.unique(rows)) == len(rows)
        levels = []
        # One level at a time bounds final-hidden memory independently of pass count.
        for name, mode, active in specs:
            hidden_list = []
            for path in cache_paths:
                cache = torch.load(path, map_location='cpu', weights_only=True)
                ids, att, tm, _ = collate(rsub, cache['idx'])
                b, rp = cache['b'].cuda(), cache['rp'].cuda()
                baseline = {t: v.cuda() for t, v in cache['baseline'].items()}
                vectors = {}
                for s, t in active:
                    if name == 'full' or name.startswith('full_'):
                        vectors[t] = cache['delta'][s].cuda() @ maps[s, t][0].T
                    else:
                        key = 'plain' if name == 'rank' else name
                        vectors[t] = cache['gamma'][s][:, :a.rank].cuda() @ device_bases[key, s, t].T
                hidden_list.append(hooked(ids, att, tm, b, rp, baseline, vectors, mode).cpu())
            he = torch.cat(hidden_list).cuda()
            met = {}
            for split in ('all', 'FIT', 'HELD'):
                mask = np.ones(len(rows), dtype=bool) if split == 'all' else np.isin(rows, split_rows[split])
                take = torch.as_tensor(mask, device='cuda')
                met[split] = metrics(hb[take], rec.lm_head.weight, he[take], rec.lm_head.weight, rows[mask], lab, loop_rows)
            levels.append(dict(name=name, mode=mode, metrics=met))
            print(name, mode, ' '.join(f'{split}: loop={m["loop"]["reduction"]:.6g} random={m["random"]["reduction"]:.6g} '
                                      f'KL_loop={m["loop"]["kl_edit_base"]:.6g} KL_random={m["random"]["kl_edit_base"]:.6g}'
                                      for split, m in met.items()), flush=True)
            del he, hidden_list
    result = dict(args=vars(a), sha256=hashes, pairs=reports, levels=levels, solutions=solution_reports,
                  geometry=geometry, partition=parts, calibration_partition=cal_parts,
                  pass_count=pass_count, seconds=time.monotonic()-start_time)
    write_results(out, result, bases, pairs)


if __name__ == '__main__':
    main()
