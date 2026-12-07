"""Sequential ridge/actbg transport with Procrustes or source-free trace mapping."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from rdiff_write import same_tokenizer, read_sequences, selected_sequences


from rdiff_apply import Moments, token_weights


class ActBg:
    """Uncentred active-target regression with all-token background penalty."""
    def __init__(self, width, rank, device='cpu'):
        self.H = torch.zeros(width, width, dtype=torch.float64, device=device)
        self.Ha = torch.zeros_like(self.H)
        self.Z = torch.zeros(rank, width, dtype=torch.float64, device=device)
        self.n = self.na = 0

    def add(self, a, g, active):
        a, g = a.double(), g.double()
        assert active.dtype == torch.bool and active.shape == (len(a),)
        assert a.shape == (len(g), len(self.H)) and g.shape[1] == len(self.Z)
        assert torch.isfinite(a).all() and torch.isfinite(g).all()
        self.H.addmm_(a.T, a)
        aa, gg = a[active], g[active]
        self.Ha.addmm_(aa.T, aa); self.Z.addmm_(gg.T, aa)
        self.n += len(a); self.na += len(aa)

    def solve(self, lam, mu):
        assert self.n > 0 and self.na > 0, 'no paired active training tokens'
        assert np.isfinite(lam) and np.isfinite(mu) and lam >= 0 and mu >= 0
        Hbg = self.H / self.n
        ridge = lam * Hbg.trace() / len(Hbg)
        assert Hbg.trace() > 0
        H = self.Ha/self.na + mu*Hbg
        H.diagonal().add_(ridge)
        C = torch.linalg.solve(H, (self.Z/self.na).T).T
        assert torch.isfinite(C).all()
        return C, torch.zeros(len(C), device=C.device, dtype=C.dtype), float(ridge)


def trace_map(y, z):
    assert y.ndim == z.ndim == 2 and len(y) == len(z) and len(y) > 1
    return trace_from_moments(len(y), y.sum(0), z.sum(0), y.T @ z)


def trace_from_moments(n, sy, sz, yz):
    assert n > 1 and torch.isfinite(yz).all()
    return (yz-torch.outer(sy, sz)/n)/n


def column_cosines(a, b):
    den = a.norm(dim=0) * b.norm(dim=0)
    assert torch.all(den > 0)
    return ((a*b).sum(0)/den).tolist()


@torch.no_grad()
def main():
    from common import load_hf, batches, collate
    from rot_common import procrustes, partition
    from rot_xcommon import checkpoint_hash, paired_texts, align_pairs, assert_file_order, read_diff
    from rot_proxy import collect_hidden, metrics
    from rot_adt import verified_save, validate_partition
    from stamp_file import sha256
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('rec', 'rdiff', 'src-file', 'map', 'rank', 'proxy-file', 'out'):
        p.add_argument('--' + key, required=True, type=int if key == 'rank' else str)
    p.add_argument('--src-base')
    p.add_argument('--mapping', choices=('procrustes', 'trace'), default='procrustes')
    p.add_argument('--compare', action='store_true')
    p.add_argument('--objective', choices=('ridge', 'actbg'), default='ridge')
    p.add_argument('--mus', default='0.1+1+10')
    p.add_argument('--rec-file')
    p.add_argument('--lambdas', default='1e-3+1e-2')
    p.add_argument('--weight', choices=('none', 'norm'), default='none')
    p.add_argument('--max-tok', type=int, default=8192)
    p.add_argument('--build')
    p.add_argument('--self', action='store_true')
    a = p.parse_args()
    assert torch.cuda.is_available() and a.max_tok > 0 and a.rank > 0
    assert not a.compare or a.mapping == 'trace'
    assert a.objective != 'actbg' or a.weight == 'none', 'actbg has its own position weighting'
    need_source = a.mapping == 'procrustes' or a.compare
    assert not need_source or a.src_base, '--src-base required for Procrustes/comparison'
    mus = [float(v) for v in a.mus.split('+')] if a.objective == 'actbg' else [0.]
    assert len(set(mus)) == len(mus) and all(np.isfinite(v) and v >= 0 for v in mus)
    pairs = [tuple(map(int, s.split(':'))) for s in a.map.split('+')]
    assert all(len(pair) == 2 for pair in pairs)
    assert all(pairs[i][1] < pairs[i + 1][1] for i in range(len(pairs) - 1)), 'recipient layers must increase'
    lambdas = [float(s) for s in a.lambdas.split('+')]
    assert len(set(lambdas)) == len(lambdas) and all(np.isfinite(x) and x >= 0 for x in lambdas)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'apply.json').exists()
    if a.build:
        assert Path(a.build).name == a.build and a.build not in ('.', '..')
        assert not (out / a.build).exists(), 'build destination already exists'
    rd = Path(a.rdiff)
    metadata = json.loads((rd / 'rdiff.json').read_text())
    hashes = dict(rec=checkpoint_hash(a.rec),
                  rdiff=sha256(str(rd / 'rdiff.npz')), rdiff_json=sha256(str(rd / 'rdiff.json')),
                  src_seqs=sha256(str(Path(a.src_file) / 'seqs.jsonl')),
                  proxy_seqs=sha256(str(Path(a.proxy_file) / 'seqs.jsonl')),
                  proxy_labels=sha256(str(Path(a.proxy_file) / 'labels.npz')))
    if need_source:
        hashes['src_base'] = checkpoint_hash(a.src_base)
        assert hashes['src_base'] == metadata['sha256']['base']
    # In trace-only mode --src-base is deliberately unused, including tokenizer and hashes.
    tok_dir = rd / 'tokenizer'
    for name, digest in metadata['sha256']['tokenizer_files'].items():
        assert Path(name).name == name and sha256(str(tok_dir/name)) == digest
    assert hashes['src_seqs'] == metadata['sha256']['seqs']
    assert hashes['rdiff'] == metadata['sha256']['rdiff']
    hashes['source_base'] = metadata['sha256']['base']
    hashes['source_edit'] = metadata['sha256']['edit']
    if a.self:
        assert hashes['rec'] == metadata['sha256']['base'] and all(s == t for s, t in pairs)
    src = load_hf(a.src_base, torch.bfloat16) if need_source else None
    rec = load_hf(a.rec, torch.bfloat16)
    seqs = read_sequences(a.src_file, metadata['vocab_size'])
    rseqs = seqs if a.rec_file is None else read_sequences(a.rec_file, rec.lm_head.weight.shape[0])
    assert_file_order(seqs, rseqs)
    assert all(0 <= token < rec.lm_head.weight.shape[0] for seq in rseqs for token in seq[0])
    with np.load(rd / 'rdiff.npz', allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    indices, offset = data['seq_index'], data['offset']
    expected_indices, expected_offset = selected_sequences(seqs, metadata['args']['max_tokens'])
    assert indices.dtype == offset.dtype == np.int64
    assert np.array_equal(indices, expected_indices) and np.array_equal(offset, expected_offset)
    required = {'layers', 'seq_index', 'offset', 'delta_kind', 'basis'} | {f'{k}_{s}' for s in data['layers'] for k in ('U', 'eig', 'gamma', 'norm', 'active')}
    assert set(data) in (required, required | {f'Z_{s}' for s in data['layers']})
    delta_kind = str(data['delta_kind'])
    assert delta_kind in ('resid', 'mlp') and str(data['basis']) in ('all', 'active')
    active = {}
    for s in data['layers']:
        norms = data[f'norm_{s}']
        mask = data[f'active_{s}']
        assert norms.shape == mask.shape == (offset[-1],) and norms.dtype == np.float16
        assert np.isfinite(norms).all() and np.all(norms >= 0)
        assert mask.dtype == bool and mask.sum() == max(1, int(np.ceil(len(mask)*metadata['args']['active_frac'])))
        active[s] = mask
        if a.mapping == 'trace':
            assert data[f'Z_{s}'].shape == data[f'gamma_{s}'].shape
            assert data[f'Z_{s}'].dtype == np.float16 and np.isfinite(data[f'Z_{s}']).all()
    aligned = {}
    if a.rec_file:
        from transformers import AutoTokenizer
        st = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
        rt = AutoTokenizer.from_pretrained(a.rec, local_files_only=True)
        hashes['rec_seqs'] = sha256(str(Path(a.rec_file) / 'seqs.jsonl'))
    else:
        same_tokenizer(tok_dir, a.rec, metadata['vocab_size'], rec.lm_head.weight.shape[0])
    for j, i in enumerate(indices):
        n = int(offset[j + 1] - offset[j])
        if a.rec_file:
            _, _, sb, rb = paired_texts(st, rt, seqs[i][0], rseqs[i][0])
            sp, rp = align_pairs(sb, rb, 0)
            aligned[j] = (sp[sp < n], rp[sp < n])
        else:
            aligned[j] = (np.arange(n), np.arange(n))
    fit = [j for j in range(len(indices)) if j % 10 != 9]
    held = [j for j in range(len(indices)) if j % 10 == 9]
    assert fit and held, 'at least ten recorded sequences required for held-out evaluation'
    originals = {t: rec.model.layers[t].mlp.down_proj.weight.detach().cpu().clone() for _, t in pairs
                 if 0 <= t < len(rec.model.layers)}
    assert len(originals) == len(pairs)

    def restore():
        for t, old in originals.items():
            rec.model.layers[t].mlp.down_proj.weight.copy_(old)

    def forward(model, sub, idx, layer, b, pos, capture=False):
        values = []
        def hook(module, args):
            values.append(args[0][b, pos].double())
        handle = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(hook) if capture else None
        try:
            ids, att, _, _ = collate(sub, idx)
            hs = model.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
            y = hs[layer + 1][b, pos].double()
        finally:
            if handle is not None:
                handle.remove()
        assert not capture or len(values) == 1
        return y, values[0] if capture else None

    def stream(which, s, t, current=False, measure_change=True):
        sub = [seqs[indices[j]] for j in which]
        rsub = [rseqs[indices[j]] for j in which]
        sizes = [(range(max(len(x[0]), len(y[0]))),) for x, y in zip(sub, rsub)]
        for idx in batches(sizes, a.max_tok, 0, shuffle=False):
            bi, si, ri, gi = [], [], [], []
            for b, q in enumerate(idx):
                j = which[q]
                sp, rp = aligned[j]
                bi.extend([b] * len(sp)); si.extend(sp); ri.extend(rp); gi.extend(offset[j] + sp)
            if not bi:
                continue
            b, sp, rp = [torch.tensor(x, device='cuda', dtype=torch.long) for x in (bi, si, ri)]
            gamma = torch.as_tensor(data[f'gamma_{s}'][gi, :a.rank].astype(np.float64), device='cuda')
            if not current:
                x = forward(src, sub, idx, s, b, sp)[0] if need_source else None
                y, _ = forward(rec, rsub, idx, t, b, rp)
                z = torch.as_tensor(data[f'Z_{s}'][gi, :a.rank].astype(np.float64), device='cuda') if a.mapping == 'trace' else None
                yield x, y, gamma, z
            else:
                ynew, acts = forward(rec, rsub, idx, t, b, rp, True)
                if not measure_change:
                    yield acts, None, gamma, torch.as_tensor(active[s][gi], device='cuda')
                    continue
                saved = {q: rec.model.layers[q].mlp.down_proj.weight.detach().cpu().clone() for q in originals}
                try:
                    restore()
                    ybase, _ = forward(rec, rsub, idx, t, b, rp)
                finally:
                    for q, W in saved.items():
                        rec.model.layers[q].mlp.down_proj.weight.copy_(W)
                yield acts, ynew - ybase, gamma, torch.as_tensor(active[s][gi], device='cuda')

    maps, reports, epsilons = {}, {}, {}
    for s, t in pairs:
        assert s in data['layers'] and (src is None or 0 <= s < len(src.model.layers))
        U = torch.as_tensor(data[f'U_{s}'], dtype=torch.float64, device='cuda')
        ds, dt = U.shape[0], originals[t].shape[0]
        assert src is None or ds == src.model.layers[s].mlp.down_proj.weight.shape[0]
        assert not need_source or dt >= ds
        assert a.rank <= U.shape[1] and torch.isfinite(U).all()
        assert data[f'gamma_{s}'].shape == (offset[-1], U.shape[1]) and data[f'gamma_{s}'].dtype == np.float16
        assert np.isfinite(data[f'gamma_{s}']).all()
        eigenvalues = data[f'eig_{s}']
        assert eigenvalues.shape == (U.shape[1],) and np.isfinite(eigenvalues).all()
        assert np.all(eigenvalues >= 0) and np.all(np.diff(eigenvalues) <= 0)
        assert torch.allclose(U.T @ U, torch.eye(U.shape[1], device='cuda', dtype=U.dtype), atol=1e-5)
        sy = torch.zeros(dt, device='cuda', dtype=torch.float64)
        sz = torch.zeros(a.rank, device='cuda', dtype=torch.float64)
        yz = torch.zeros(dt, a.rank, device='cuda', dtype=torch.float64)
        if need_source:
            sx = torch.zeros(ds, device='cuda', dtype=torch.float64)
            yx = torch.zeros(dt, ds, device='cuda', dtype=torch.float64)
        n, xx, yy, norm = 0, 0., 0., 0.
        for x, y, g, z in stream(fit, s, t):
            n += len(y); sy += y.sum(0)
            norm += float(g.norm(dim=1).sum())
            if z is not None:
                sz += z.sum(0); yz.addmm_(y.T, z)
            if need_source:
                sx += x.sum(0); xx += float(x.square().sum())
                yy += float(y.square().sum()); yx.addmm_(y.T, x)
        assert n > 1
        report = dict(fit_tokens=n, weight_eps=norm/n)
        if need_source:
            R, k, mx, my = procrustes(n, sx, sy, yx, xx, yy)
            k = float(k)
            assert np.isfinite(k) and k > 0
            ex, ey = xx-float(sx.square().sum())/n, yy-float(sy.square().sum())/n
            err = ey+k*k*ex-2*k*float((R*(yx-torch.outer(sy,sx)/n)).sum())
            report.update(procrustes_r2=1-err/ey, scale=k)
            proc = k * R @ U[:, :a.rank]
        if a.mapping == 'trace':
            mapped = trace_from_moments(n, sy, sz, yz)
            if a.compare:
                report['trace_procrustes_cosine'] = column_cosines(mapped, proc)
            if a.self:
                report['trace_identity_cosine'] = column_cosines(mapped, U[:, :a.rank])
        else:
            mapped = proc
        if a.self:
            assert ds == dt
            mapped = U[:, :a.rank]
        assert torch.isfinite(mapped).all() and torch.linalg.matrix_rank(mapped) == a.rank
        maps[s, t] = mapped
        epsilons[s, t] = norm/n
        reports[f'{s}:{t}'] = report
        print('map', s, t, report, flush=True)
    del src
    proxy_seqs, lab = read_diff(a.proxy_file, rec.lm_head.weight.shape[0])
    # The CLI has no --rot-json: discover only explicit recipient/proxy sidecars.
    candidates = list(dict.fromkeys([Path(a.rec).resolve() / 'rot.json',
                                     Path(a.proxy_file).resolve() / 'rot.json']))
    existing = [path for path in candidates if path.is_file()]
    assert len(existing) <= 1, 'ambiguous rot.json partition'
    if existing:
        path = existing[0]
        meta = json.loads(path.read_text())
        assert meta['sha256']['rec'] == hashes['rec']
        assert meta['sha256']['seqs'] == hashes['proxy_seqs'] and meta['sha256']['labels'] == hashes['proxy_labels']
        parts = meta['partition']
        hashes['proxy_rot_json'] = sha256(str(path))
    else:
        defaults = SimpleNamespace(skip_first=16, max_fit_tokens=400000, n_loop=12, n_rand=8)
        parts = partition(len(proxy_seqs), lab['offset'], lab['strong'], [len(s[0]) for s in proxy_seqs], defaults)
    validate_partition(parts, len(proxy_seqs))
    pick = parts['loop'] + parts['random']
    loop_rows = np.concatenate([np.arange(lab['offset'][i], lab['offset'][i + 1]) for i in parts['loop']])
    hb, rows = collect_hidden(rec, proxy_seqs, pick, lab['offset'], a.max_tok)
    if rec.lm_head.weight.shape[0] != 248320:
        from rot_xproxy import metrics
    results, best, best_weights = [], None, None
    for mu, lam in ((mu, lam) for mu in mus for lam in lambdas):
        restore()
        item = dict(relative_lambda=lam, mu=mu, pairs={})
        try:
            for s, t in pairs:
                B = maps[s, t]
                inverse = torch.linalg.pinv(B)
                train = (ActBg if a.objective == 'actbg' else Moments)(originals[t].shape[1], a.rank, 'cuda')
                diagnostic = Moments(originals[t].shape[1], a.rank, 'cuda')
                for which, moments in ((fit, train), (held, diagnostic)):
                    for acts, change, g, mask in stream(which, s, t, True, delta_kind == 'resid'):
                        missing = g if delta_kind == 'mlp' else g - change @ inverse.T
                        # Held-out scores are unweighted; the training objective alone uses weights.
                        w = token_weights(g, a.weight, epsilons[s, t]) if which is fit else None
                        if which is fit and a.objective == 'actbg':
                            moments.add(acts, missing, mask)
                        else:
                            moments.add(acts, missing, w)
                C, intercept, ridge = train.solve(lam, mu) if a.objective == 'actbg' else train.solve(lam)
                stat = dict(regression_r2=diagnostic.r2(C, intercept),
                            regression_r2_no_intercept=diagnostic.r2(C, torch.zeros_like(intercept)), ridge=ridge)
                delta = (B @ C).float()
                W = rec.model.layers[t].mlp.down_proj.weight
                before = W.float().clone()
                W.copy_((before + delta).to(W.dtype))
                assert torch.isfinite(W).all()
                stat.update(delta_fro=float(delta.norm()), realized_delta_fro=float((W.float()-before).norm()))
                item['pairs'][f'{s}:{t}'] = stat
                del train, diagnostic, C, delta, before
            for s, t in pairs:
                B = maps[s, t]
                inverse = torch.linalg.pinv(B)
                error, residual_error, total, n = 0., 0., 0., 0
                W = rec.model.layers[t].mlp.down_proj.weight
                local_weight = W.double() - originals[t].to(device=W.device, dtype=torch.float64)
                for acts, change, g, mask in stream(held, s, t, True):
                    residual_error += float((change @ inverse.T-g).square().sum())
                    realized = acts @ local_weight.T if delta_kind == 'mlp' else change
                    error += float((realized @ inverse.T-g).square().sum())
                    total += float(g.square().sum()); n += len(g)
                assert n > 0 and total > 0
                item['pairs'][f'{s}:{t}'].update(realized_r2=1-error/total,
                    residual_realized_r2=1-residual_error/total, held_tokens=n,
                    realized_target_kind=delta_kind)
            he, rr = collect_hidden(rec, proxy_seqs, pick, lab['offset'], a.max_tok)
            assert np.array_equal(rows, rr)
            met = metrics(hb, rec.lm_head.weight, he, rec.lm_head.weight, rows, lab, loop_rows)
            item['proxy'] = met
            del he
            print('mu', mu, 'lambda', lam, 'loop reduction', met['loop']['reduction'], 'random reduction',
                  met['random']['reduction'], 'KL(edit||base) loop', met['loop']['kl_edit_base'],
                  'random', met['random']['kl_edit_base'], flush=True)
            results.append(item)
            if best is None or met['loop']['reduction'] > best['proxy']['loop']['reduction']:
                best = item
                best_weights = {t: rec.model.layers[t].mlp.down_proj.weight.detach().cpu().clone() for t in originals}
        finally:
            restore()
    result = dict(args=vars(a), sha256=hashes, pairs=reports, lambdas=results, partition=parts,
                  fit_sequences=fit, held_sequences=held, best_lambda=best['relative_lambda'], best_mu=best['mu'])
    if a.build:
        for t, W in best_weights.items():
            rec.model.layers[t].mlp.down_proj.weight.copy_(W)
        result['build'] = verified_save(rec, a.rec, out / a.build, set(originals))
        restore()
    with (out / 'apply.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
