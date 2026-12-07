"""Sequential closed-form transport of a recorded residual edit. No gradient steps."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from rdiff_write import same_tokenizer, read_sequences, selected_sequences


class Moments:
    """Weighted, centred multi-output ridge sufficient statistics."""
    def __init__(self, width, rank, device='cpu'):
        assert width > 0 and rank > 0
        self.n, self.mass = 0, 0.
        self.H = torch.zeros(width, width, dtype=torch.float64, device=device)
        self.Z = torch.zeros(rank, width, dtype=torch.float64, device=device)
        self.sa = torch.zeros(width, dtype=torch.float64, device=device)
        self.sg = torch.zeros(rank, dtype=torch.float64, device=device)
        self.gg = torch.zeros((), dtype=torch.float64, device=device)

    def add(self, a, g, weights=None):
        a, g = a.double(), g.double()
        w = torch.ones(len(a), device=a.device, dtype=a.dtype) if weights is None else weights.double()
        assert a.shape == (len(g), len(self.sa)) and g.shape[1:] == self.sg.shape
        assert w.shape == (len(a),) and torch.all(w > 0)
        assert all(torch.isfinite(v).all() for v in (a, g, w))
        self.n += len(a)
        self.mass += float(w.sum())
        self.H.addmm_(a.T, w[:, None] * a)
        self.Z.addmm_(g.T, w[:, None] * a)
        self.sa += (w[:, None] * a).sum(0)
        self.sg += (w[:, None] * g).sum(0)
        self.gg += (w[:, None] * g.square()).sum()

    def solve(self, lam, center=True):
        # center=True (the first version, every write up to 2026-12-07): ridge regression WITH an intercept; the write
        # keeps the weights C and drops the intercept (a down-projection has no bias to hold it).
        # center=False (2026-12-07, --fit linear; public-repository review, Codex C2-R01): the least squares of the
        # write itself, weights with no intercept. The ridge is the centred fit's in both, so that the two differ in
        # the intercept alone.
        assert self.n > 1 and np.isfinite(lam) and lam >= 0
        Hc = self.H - torch.outer(self.sa, self.sa) / self.mass
        assert float(Hc.trace()) > 0
        ridge = lam * Hc.trace() / len(self.sa)
        if center:
            H, Z = Hc, self.Z - torch.outer(self.sg, self.sa) / self.mass
        else:
            H, Z = self.H.clone(), self.Z
        H.diagonal().add_(ridge)
        C = torch.linalg.solve(H, Z.T).T
        intercept = (self.sg - C @ self.sa) / self.mass if center else torch.zeros_like(self.sg)
        assert torch.isfinite(C).all() and torch.isfinite(intercept).all()
        return C, intercept, float(ridge)

    def rank_one_term(self, lam):
        # For the same moments and ridge the two fits differ by a rank-one term: C_linear = C_affine + b m^T, with b the
        # intercept of the affine fit and m = (H + ridge I)^-1 s_a. Returns that term (C_linear - C_affine), b, m, both
        # weight matrices and the ridge. `--fit rank1` writes only this term at each layer (2026-12-08; the post's box
        # "Rotation edits"). Layers are fitted in sequence, each after the earlier writes, so the moments of a later
        # layer depend on what was written before: the run is its own sequence of fits, and the linear write is not
        # the affine run's weights plus this run's terms.
        Ca, b, ridge = self.solve(lam, True)
        Cl, _, _ = self.solve(lam, False)
        H = self.H.clone()
        H.diagonal().add_(ridge)
        m = torch.linalg.solve(H, self.sa)
        return Cl - Ca, b, m, Ca, Cl, ridge

    def r2(self, C, intercept):
        total = self.gg - self.sg.square().sum() / self.mass
        assert self.n > 1 and float(total) > 0, 'undefined held-out R2'
        error = (self.gg - 2 * (C * self.Z).sum() + ((C @ self.H) * C).sum()
                 + self.mass * intercept.square().sum() + 2 * intercept @ (C @ self.sa - self.sg))
        assert float(error) >= -1e-7 * max(1., float(self.gg))
        return 1 - float(error / total)


def token_weights(gamma, mode, eps):
    assert mode in ('none', 'norm')
    if mode == 'none':
        return torch.ones(len(gamma), dtype=torch.float64, device=gamma.device)
    assert np.isfinite(eps) and eps > 0, 'norm weights require a nonzero fit signal'
    return gamma.double().norm(dim=1) + eps


def rank_one_diagnostic(C, b, m, Ca, Cl):
    """Report a zero correction without dividing by zero; its cosine is undefined."""
    residual = float((C - torch.outer(b, m)).norm())
    fn, fa, fl = float(C.norm()), float(Ca.norm()), float(Cl.norm())
    return dict(relative_residual=residual / fn if fn > 0 else None,
                absolute_residual=residual, fro_affine=fa, fro_linear=fl, fro_rank1=fn,
                cosine_affine_rank1=float((Ca * C).sum()) / (fa * fn) if fa * fn > 0 else None)


@torch.no_grad()
def main():
    from common import load_hf, batches, collate
    from rot_common import procrustes, partition
    from rot_xcommon import checkpoint_hash, paired_texts, align_pairs, assert_file_order, read_diff
    from rot_proxy import collect_hidden, metrics
    from rot_adt import verified_save, validate_partition
    from stamp_file import sha256
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('src-base', 'rec', 'rdiff', 'src-file', 'map', 'rank', 'proxy-file', 'out'):
        p.add_argument('--' + key, required=True, type=int if key == 'rank' else str)
    p.add_argument('--rec-file')
    p.add_argument('--lambdas', default='1e-3+1e-2+1e-1')
    p.add_argument('--weight', choices=('none', 'norm'), default='none')
    p.add_argument('--max-tok', type=int, default=8192)
    p.add_argument('--build')
    p.add_argument('--self', action='store_true')
    # 2026-12-03: positions before --skip-first are left out of the map and the regression (rot_fit.py and rot_xfit.py skip
    # 16: a recipient's first tokens can carry states hundreds of times the usual norm, and the map's scale sqrt(ey/ex)
    # follows them). Default 0 = the first version. --min-reduction: with --build, save nothing unless the best loop
    # reduction reaches it (apply.json is still written; exit code 5).
    p.add_argument('--skip-first', type=int, default=0)
    # 2026-12-03 (RL mask, wave RDC2): --alpha multiplies the recorded coefficients (the edit's strength; default 1).
    # --control-basis SEED writes every pair's update along random orthonormal directions in place of the mapped basis
    # (same fitting and scaling procedure; the write points elsewhere). Later pairs are fitted sequentially on
    # each run's resulting states, so their activations and coefficients need not equal the non-control run's.
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--control-basis', type=int)
    # 2026-12-03: --raw-states reads the last layer's state from the layer's own output, not from hidden_states
    # (whose last entry is after the final norm); use it with a file written with --raw-states. Default off.
    p.add_argument('--raw-states', action='store_true')
    p.add_argument('--min-reduction', type=float)
    # --fit linear (the default since 2026-12-08, and the write behind the post's numbers) solves the least squares of the
    # weight change itself. --fit affine is the first version: it fits the regression with an intercept and writes only
    # its weights (Moments.solve).
    p.add_argument('--fit', choices=('affine', 'linear', 'rank1'), default='linear')   # rank1: only the term by which the two fits differ
    a = p.parse_args()
    assert torch.cuda.is_available() and a.max_tok > 0 and a.rank > 0 and a.skip_first >= 0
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
    hashes = dict(src_base=checkpoint_hash(a.src_base), rec=checkpoint_hash(a.rec),
                  rdiff=sha256(str(rd / 'rdiff.npz')), rdiff_json=sha256(str(rd / 'rdiff.json')),
                  src_seqs=sha256(str(Path(a.src_file) / 'seqs.jsonl')),
                  proxy_seqs=sha256(str(Path(a.proxy_file) / 'seqs.jsonl')),
                  proxy_labels=sha256(str(Path(a.proxy_file) / 'labels.npz')))
    assert hashes['src_base'] == metadata['sha256']['base']
    assert hashes['src_seqs'] == metadata['sha256']['seqs']
    assert hashes['rdiff'] == metadata['sha256']['rdiff']
    hashes['source_edit'] = metadata['sha256']['edit']
    # 2026-12-07 (reviews: Codex C2-R02, agy H2-4): the record and the write read the last layer's state the same way
    assert bool(metadata['args'].get('raw_states', False)) == a.raw_states, 'the record and the write differ in --raw-states'
    if a.self:
        assert hashes['rec'] == hashes['src_base'] and all(s == t for s, t in pairs)
    src, rec = load_hf(a.src_base, torch.bfloat16), load_hf(a.rec, torch.bfloat16)
    seqs = read_sequences(a.src_file, src.lm_head.weight.shape[0])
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
        same_tokenizer(a.src_base, a.rec, src.lm_head.weight.shape[0], rec.lm_head.weight.shape[0])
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
            box = []
            last = a.raw_states and layer == len(model.model.layers) - 1
            raw = model.model.layers[layer].register_forward_hook(
                lambda m, i, o: box.append(o[0] if isinstance(o, tuple) else o)) if last else None
            try:   # one pass: a second one would call the down_proj hook above twice
                hs = model.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
            finally:
                if raw is not None:
                    raw.remove()
            assert not last or len(box) == 1
            y = (box[0] if last else hs[layer + 1])[b, pos].double()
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
            if not current:
                x, _ = forward(src, sub, idx, s, b, sp)
                y, _ = forward(rec, rsub, idx, t, b, rp)
                yield x, y, gamma
            else:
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
        assert s in data['layers'] and 0 <= s < len(src.model.layers)
        U = torch.as_tensor(data[f'U_{s}'], dtype=torch.float64, device='cuda')
        ds, dt = U.shape[0], originals[t].shape[0]
        assert ds == src.model.layers[s].mlp.down_proj.weight.shape[0] and dt >= ds
        assert a.rank <= U.shape[1] and torch.isfinite(U).all()
        assert data[f'gamma_{s}'].shape == (offset[-1], U.shape[1]) and data[f'gamma_{s}'].dtype == np.float16
        assert np.isfinite(data[f'gamma_{s}']).all()
        eigenvalues = data[f'eig_{s}']
        assert eigenvalues.shape == (U.shape[1],) and np.isfinite(eigenvalues).all()
        assert np.all(eigenvalues >= 0) and np.all(np.diff(eigenvalues) <= 0)
        assert torch.allclose(U.T @ U, torch.eye(U.shape[1], device='cuda', dtype=U.dtype), atol=1e-5)
        sx, sy = torch.zeros(ds, device='cuda', dtype=torch.float64), torch.zeros(dt, device='cuda', dtype=torch.float64)
        yx = torch.zeros(dt, ds, device='cuda', dtype=torch.float64)
        n, xx, yy, norm = 0, 0., 0., 0.
        for x, y, g in stream(fit, s, t):
            n += len(x); sx += x.sum(0); sy += y.sum(0)
            xx += float(x.square().sum()); yy += float(y.square().sum()); yx.addmm_(y.T, x)
            norm += float(g.norm(dim=1).sum())
        R, k, mx, my = procrustes(n, sx, sy, yx, xx, yy)
        if a.self:
            R, k = torch.eye(ds, device='cuda', dtype=torch.float64), 1.
        k = float(k)
        assert np.isfinite(k) and k > 0
        ex, ey = xx - float(sx.square().sum()) / n, yy - float(sy.square().sum()) / n
        err = ey + k*k*ex - 2*k*float((R * (yx - torch.outer(sy, sx)/n)).sum())
        maps[s, t] = (R @ U[:, :a.rank], k)
        epsilons[s, t] = norm/n
        reports[f'{s}:{t}'] = dict(procrustes_r2=1-err/ey, scale=k, fit_tokens=n, weight_eps=norm/n)
        print('map', s, t, reports[f'{s}:{t}'], flush=True)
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
    for lam in lambdas:
        restore()
        item = dict(relative_lambda=lam, pairs={})
        try:
            for s, t in pairs:
                B, k = maps[s, t]
                train = Moments(originals[t].shape[1], a.rank, 'cuda')
                diagnostic = Moments(originals[t].shape[1], a.rank, 'cuda')
                for which, moments in ((fit, train), (held, diagnostic)):
                    for acts, change, g in stream(which, s, t, True):
                        missing = g - change @ B / k
                        # Held-out scores are unweighted; the training objective alone uses weights.
                        w = token_weights(g, a.weight, epsilons[s, t]) if which is fit else None
                        moments.add(acts, missing, w)
                identity = None
                if a.fit == 'rank1':
                    C, b, m, Ca, Cl, ridge = train.rank_one_term(lam)
                    intercept = torch.zeros_like(b)
                    identity = rank_one_diagnostic(C, b, m, Ca, Cl)
                else:
                    C, intercept, ridge = train.solve(lam, a.fit == 'affine')
                stat = dict(regression_r2=diagnostic.r2(C, intercept),
                            regression_r2_no_intercept=diagnostic.r2(C, torch.zeros_like(intercept)), ridge=ridge)
                if identity is not None:
                    stat['rank1_identity'] = identity
                if a.control_basis is None:
                    delta = (k * B @ C).float()
                else:
                    gen = torch.Generator().manual_seed(1000003 * a.control_basis + 1009 * s + t)
                    Bc = torch.linalg.qr(torch.randn(B.shape[0], B.shape[1], generator=gen, dtype=torch.float64))[0].to(B.device)
                    delta = (k * Bc @ C).float()
                W = rec.model.layers[t].mlp.down_proj.weight
                before = W.float().clone()
                W.copy_((before + delta).to(W.dtype))
                assert torch.isfinite(W).all()
                stat.update(delta_fro=float(delta.norm()), realized_delta_fro=float((W.float()-before).norm()))
                item['pairs'][f'{s}:{t}'] = stat
                del train, diagnostic, C, delta, before
            for s, t in pairs:
                B, k = maps[s, t]
                error, total, n = 0., 0., 0
                for acts, change, g in stream(held, s, t, True):
                    error += float((change @ B/k-g).square().sum())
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
