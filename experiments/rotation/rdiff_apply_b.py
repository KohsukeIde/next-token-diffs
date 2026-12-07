"""Write a supplied residual basis using rdiff_apply's sequential regression.

With --basis-key plain, this is algebraically equal to rdiff_apply.py for the
same arguments (up to floating point/storage rounding): B = k B_unit,
change @ B @ inv(B.T @ B) = change @ B_unit / k, and Delta W = B @ C.
No source model is loaded and no map is fitted.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

BASIS_KEYS = ('plain', 'matched', 'matched_diag', 'matched_scale')


def dual_coefficients(change, basis):
    change, basis = np.asarray(change, dtype=np.float64), np.asarray(basis, dtype=np.float64)
    assert basis.ndim == 2 and change.shape[-1] == basis.shape[0]
    assert np.isfinite(change).all() and np.isfinite(basis).all()
    assert np.linalg.matrix_rank(basis) == basis.shape[1]
    return change @ np.linalg.pinv(basis).T   # 2026-12-03 (agy review): pseudoinverse, B^T B squares the condition number


def load_bases(path, pairs, rank, key):
    assert key in BASIS_KEYS and rank > 0
    with np.load(path, allow_pickle=False) as z:
        pp = z['pairs']
        assert pp.dtype == np.int64 and np.array_equal(pp, np.asarray(pairs, dtype=np.int64))
        assert set(z.files) == {'pairs'} | {f'{k}_{s}_{t}' for s, t in pairs for k in BASIS_KEYS}
        result = {}
        for s, t in pairs:
            B = z[f'{key}_{s}_{t}']
            assert B.dtype == np.float32 and B.ndim == 2 and B.shape[1] == rank
            assert np.isfinite(B).all() and np.linalg.matrix_rank(B.astype(np.float64)) == rank
            result[s, t] = B
        return result


def main():
    import torch
    with torch.no_grad():
        run()


def run():
    from common import load_hf, batches, collate
    import torch
    from rdiff_apply import Moments, token_weights
    from rdiff_write import same_tokenizer, read_sequences, selected_sequences
    from transformers import AutoConfig
    from rot_common import partition
    from rot_xcommon import checkpoint_hash, paired_texts, align_pairs, assert_file_order, read_diff
    from rot_proxy import collect_hidden, metrics
    from rot_adt import verified_save, validate_partition
    from stamp_file import sha256
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('src-base', 'rec', 'rdiff', 'src-file', 'map', 'rank', 'proxy-file', 'out'):
        p.add_argument('--' + key, required=True, type=int if key == 'rank' else str)
    p.add_argument('--rec-file')
    p.add_argument('--basis-file', required=True)
    p.add_argument('--basis-key', required=True, choices=BASIS_KEYS)
    p.add_argument('--lambdas', default='1e-3+1e-2+1e-1')
    p.add_argument('--weight', choices=('none', 'norm'), default='none')
    p.add_argument('--max-tok', type=int, default=8192)
    p.add_argument('--build')
    p.add_argument('--self', action='store_true')
    # Preserve rdiff_apply's default; pass the limit run's --skip-first explicitly.
    p.add_argument('--skip-first', type=int, default=0)
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--min-reduction', type=float)
    p.add_argument('--fit', choices=('affine', 'linear'), default='linear')   # as rdiff_apply.py (default linear since 2026-12-08)
    a = p.parse_args()
    assert torch.cuda.is_available() and a.max_tok > 0 and a.rank > 0 and a.skip_first >= 0
    assert np.isfinite(a.alpha)
    pairs = [tuple(map(int, s.split(':'))) for s in a.map.split('+')]
    assert pairs and all(len(pair) == 2 and min(pair) >= 0 for pair in pairs)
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
    hashes = dict(src_base=checkpoint_hash(a.src_base), rec=checkpoint_hash(a.rec),
                  rdiff=sha256(str(rd / 'rdiff.npz')), rdiff_json=sha256(str(rd / 'rdiff.json')),
                  src_seqs=sha256(str(Path(a.src_file) / 'seqs.jsonl')),
                  proxy_seqs=sha256(str(Path(a.proxy_file) / 'seqs.jsonl')),
                  proxy_labels=sha256(str(Path(a.proxy_file) / 'labels.npz')))
    assert hashes['src_base'] == metadata['sha256']['base']
    assert hashes['src_seqs'] == metadata['sha256']['seqs']
    assert hashes['rdiff'] == metadata['sha256']['rdiff']
    hashes['source_edit'] = metadata['sha256']['edit']
    if a.self:
        assert hashes['rec'] == hashes['src_base'] and all(s == t for s, t in pairs)
    src_config = AutoConfig.from_pretrained(a.src_base, local_files_only=True)
    # 2026-12-03 (agy review): composite configs keep vocab_size under text_config
    src_vocab = getattr(src_config, 'vocab_size', None) or src_config.get_text_config().vocab_size
    rec = load_hf(a.rec, torch.bfloat16)
    # 2026-12-07 (reviews: Codex C2-R02, agy H2-4): this writer reads hidden_states, whose last entry is taken after the
    # final norm, and has no --raw-states. It therefore refuses the last layer on either side: a record of raw states
    # at the source's last layer, or a write into the recipient's last layer (use rdiff_apply.py --raw-states).
    src_layers = getattr(src_config, 'num_hidden_layers', None) or src_config.get_text_config().num_hidden_layers
    assert all(t < len(rec.model.layers) - 1 for _, t in pairs), 'the basis writer does not write the last layer'
    assert all(s < src_layers - 1 for s, _ in pairs), 'the basis writer does not read the last layer'
    seqs = read_sequences(a.src_file, src_vocab)
    hashes['basis'] = sha256(a.basis_file)
    stored_bases = load_bases(a.basis_file, pairs, a.rank, a.basis_key)
    rseqs = seqs if a.rec_file is None else read_sequences(a.rec_file, rec.lm_head.weight.shape[0])
    assert_file_order(seqs, rseqs)
    assert all(0 <= token < rec.lm_head.weight.shape[0] for seq in rseqs for token in seq[0])
    with np.load(rd / 'rdiff.npz', allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    indices, offset = data['seq_index'], data['offset']
    expected_indices, expected_offset = selected_sequences(seqs, metadata['args']['max_tokens'])
    assert indices.dtype == offset.dtype == np.int64
    assert np.array_equal(indices, expected_indices) and np.array_equal(offset, expected_offset)
    assert set(data) == {'layers', 'seq_index', 'offset'} | {f'{k}_{s}' for s in data['layers'] for k in ('U', 'eig', 'gamma')}
    aligned = {}
    if a.rec_file:
        from transformers import AutoTokenizer
        st = AutoTokenizer.from_pretrained(a.src_base, local_files_only=True)
        rt = AutoTokenizer.from_pretrained(a.rec, local_files_only=True)
        hashes['rec_seqs'] = sha256(str(Path(a.rec_file) / 'seqs.jsonl'))
    else:
        same_tokenizer(a.src_base, a.rec, src_vocab, rec.lm_head.weight.shape[0])
    for j, i in enumerate(indices):
        n = int(offset[j + 1] - offset[j])
        if a.rec_file:
            _, _, sb, rb = paired_texts(st, rt, seqs[i][0], rseqs[i][0])
            sp, rp = align_pairs(sb, rb, a.skip_first)
            aligned[j] = (sp[sp < n], rp[sp < n])
        else:
            aligned[j] = (np.arange(min(a.skip_first, n), n), np.arange(min(a.skip_first, n), n))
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

    def stream(which, s, t, current=False):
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
            gamma = a.alpha * torch.as_tensor(data[f'gamma_{s}'][gi, :a.rank].astype(np.float64), device='cuda')
            assert current
            ynew, acts = forward(rec, rsub, idx, t, b, rp, True)
            saved = {q: rec.model.layers[q].mlp.down_proj.weight.detach().cpu().clone() for q in originals}
            try:
                restore()
                ybase, _ = forward(rec, rsub, idx, t, b, rp)
            finally:
                for q, W in saved.items():
                    rec.model.layers[q].mlp.down_proj.weight.copy_(W)
            yield acts, ynew - ybase, gamma

    maps, reports, epsilons = {}, {}, {}
    for s, t in pairs:
        assert s in data['layers']
        U = data[f'U_{s}']
        assert U.ndim == 2 and a.rank <= U.shape[1] and np.isfinite(U).all()
        assert np.allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-5)
        g = data[f'gamma_{s}']
        assert g.shape == (offset[-1], U.shape[1]) and g.dtype == np.float16 and np.isfinite(g).all()
        eig = data[f'eig_{s}']
        assert eig.shape == (U.shape[1],) and np.isfinite(eig).all()
        assert np.all(eig >= 0) and np.all(np.diff(eig) <= 0)
        B = torch.as_tensor(stored_bases[s, t], dtype=torch.float64, device='cuda')
        assert B.shape == (originals[t].shape[0], a.rank)
        dual = torch.linalg.pinv(B).T
        assert torch.isfinite(dual).all()
        maps[s, t] = B, dual
        norm, n = 0., 0
        for j in fit:
            sp, _ = aligned[j]
            gamma = a.alpha * g[offset[j] + sp, :a.rank].astype(np.float64)
            norm += float(np.linalg.norm(gamma, axis=1).sum()); n += len(sp)
        assert n > 1
        epsilons[s, t] = norm / n
        reports[f'{s}:{t}'] = dict(basis_key=a.basis_key, fit_tokens=n, weight_eps=norm/n)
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
    for lam in lambdas:
        restore()
        item = dict(relative_lambda=lam, pairs={})
        try:
            for s, t in pairs:
                B, dual = maps[s, t]
                train = Moments(originals[t].shape[1], a.rank, 'cuda')
                diagnostic = Moments(originals[t].shape[1], a.rank, 'cuda')
                for which, moments in ((fit, train), (held, diagnostic)):
                    for acts, change, g in stream(which, s, t, True):
                        missing = g - change @ dual
                        # Held-out scores are unweighted; the training objective alone uses weights.
                        w = token_weights(g, a.weight, epsilons[s, t]) if which is fit else None
                        moments.add(acts, missing, w)
                C, intercept, ridge = train.solve(lam, a.fit == 'affine')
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
                B, dual = maps[s, t]
                error, total, n = 0., 0., 0
                for acts, change, g in stream(held, s, t, True):
                    error += float((change @ dual-g).square().sum())
                    total += float(g.square().sum()); n += len(g)
                assert n > 0 and total > 0
                item['pairs'][f'{s}:{t}'].update(realized_r2=1-error/total, held_tokens=n)
            he, rr = collect_hidden(rec, proxy_seqs, pick, lab['offset'], a.max_tok)
            assert np.array_equal(rows, rr)
            met = metrics(hb, rec.lm_head.weight, he, rec.lm_head.weight, rows, lab, loop_rows)
            item['proxy'] = met
            del he
            print('lambda', lam, 'loop reduction', met['loop']['reduction'], 'random reduction',
                  met['random']['reduction'], 'KL(edit||base) loop', met['loop']['kl_edit_base'],
                  'random', met['random']['kl_edit_base'], flush=True)
            results.append(item)
            if best is None or met['loop']['reduction'] > best['proxy']['loop']['reduction']:
                best = item
                best_weights = {t: rec.model.layers[t].mlp.down_proj.weight.detach().cpu().clone() for t in originals}
        finally:
            restore()
    result = dict(args=vars(a), sha256=hashes, pairs=reports, lambdas=results, partition=parts,
                  fit_sequences=fit, held_sequences=held, best_lambda=best['relative_lambda'])
    refused = a.build and a.min_reduction is not None and best['proxy']['loop']['reduction'] < a.min_reduction
    if refused:
        result['build_refused'] = dict(best_loop_reduction=best['proxy']['loop']['reduction'], min_reduction=a.min_reduction)
    if a.build and not refused:
        for t, W in best_weights.items():
            rec.model.layers[t].mlp.down_proj.weight.copy_(W)
        result['build'] = verified_save(rec, a.rec, out / a.build, set(originals))
        restore()
    with (out / 'apply.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    if refused:
        print('BUILD REFUSED: best loop reduction', best['proxy']['loop']['reduction'], '<', a.min_reduction, flush=True)
        raise SystemExit(5)


if __name__ == '__main__':
    main()
