"""Closed-form activation-delta transport (2026-12-03).
Usage: python rot_adt.py --src DIR --edit DIR --rec DIR --source SOURCE_NPZ --rot ROT_NPZ --rot-json ROT_JSON --file DIFF_DIR --out DIR
Multiple pair sets use semicolons, e.g. --pairs '15:15+19:19;15:16+19:20'.
Centred ridge includes an intercept for diagnostics; the requested weight-only port
uses c without that intercept. Both held-out R2 values are reported explicitly.
"""
import argparse
import gc
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from common import batches, collate, load_hf, save_student
from rot_common import down_proj_name
from rot_proxy import collect_hidden, metrics, tensor_checksum
from rot_xcommon import (align_pairs, paired_texts, assert_file_order,
                         checkpoint_hash, checkpoint_files, read_diff)
from stamp_file import sha256


class Moments:
    """Float64 sufficient statistics for centred scalar ridge regression."""
    def __init__(self, width, device='cpu'):
        assert width > 0
        self.n = 0
        self.H = torch.zeros(width, width, dtype=torch.float64, device=device)
        self.z = torch.zeros(width, dtype=torch.float64, device=device)
        self.sh = torch.zeros_like(self.z)
        self.sg = torch.zeros((), dtype=torch.float64, device=device)
        self.gg = torch.zeros_like(self.sg)

    def add(self, h, gamma):
        h, gamma = h.double(), gamma.double()
        assert h.ndim == 2 and h.shape[1] == len(self.z) and gamma.shape == (len(h),)
        assert torch.isfinite(h).all() and torch.isfinite(gamma).all()
        self.n += len(h)
        self.H.addmm_(h.T, h)
        self.z += h.T @ gamma
        self.sh += h.sum(0)
        self.sg += gamma.sum()
        self.gg += gamma @ gamma

    def solve(self, relative_lambda):
        assert self.n > 1 and np.isfinite(relative_lambda) and relative_lambda >= 0
        mh, mg = self.sh / self.n, self.sg / self.n
        H = self.H - self.n * torch.outer(mh, mh)
        z = self.z - self.n * mg * mh
        ridge = relative_lambda * H.trace() / len(z)
        assert float(H.trace()) > 0
        H.diagonal().add_(ridge)
        c = torch.linalg.solve(H, z)
        intercept = mg - mh @ c
        assert torch.isfinite(c).all() and torch.isfinite(intercept)
        return c, intercept, float(ridge)

    def r2(self, c, intercept):
        assert self.n > 1
        total = self.gg - self.sg.square() / self.n
        assert float(total) > 0, 'constant diagnostic gamma'
        error = (self.gg - 2 * c @ self.z + c @ self.H @ c
                 + self.n * intercept ** 2 + 2 * intercept * (self.sh @ c - self.sg))
        assert float(error) >= -1e-7 * float(self.gg), 'negative squared error'
        return 1 - float(error / total)


def gamma_signal(h, cols, a):
    cols = torch.as_tensor(cols, dtype=torch.long, device=h.device)
    a = torch.as_tensor(a, dtype=torch.float64, device=h.device)
    assert h.ndim == 2 and cols.ndim == 1 and a.shape == cols.shape and len(cols) > 0
    assert len(cols.unique()) == len(cols) and int(cols.min()) >= 0 and int(cols.max()) < h.shape[1]
    result = h[:, cols].double() @ a
    assert torch.isfinite(result).all()
    return result


def validate_partition(parts, n):
    keys = ('fit', 'diagnostic', 'loop', 'random')
    for k in keys:
        assert isinstance(parts[k], list) and parts[k] and len(set(parts[k])) == len(parts[k])
        assert all(type(i) is int and 0 <= i < n for i in parts[k])
    for j, k in enumerate(keys):
        for other in keys[j + 1:]:
            assert not set(parts[k]) & set(parts[other]), (k, other)


def input_hashes(rec, rot, rot_json, file):
    return dict(rec=checkpoint_hash(rec), rot=sha256(rot), rot_json=sha256(rot_json),
                seqs=sha256(str(Path(file) / 'seqs.jsonl')),
                labels=sha256(str(Path(file) / 'labels.npz')))


def verify_hashes(hashes, metadata, keys):
    for key in keys:
        assert hashes[key] == metadata['sha256'][key], 'rotation provenance mismatch: ' + key


def verify_source(source, src, edit, layers):
    """Validate source.npz against actual checkpoints without requiring a sidecar."""
    from safetensors import safe_open
    def weights(directory):
        result = {}
        _, shards = checkpoint_files(directory)
        for shard in shards:
            with safe_open(str(shard), framework='pt', device='cpu') as f:
                for s in layers:
                    names = [k for k in f.keys() if k.endswith('layers.%d.mlp.down_proj.weight' % s)]
                    assert len(names) <= 1
                    if names:
                        assert s not in result
                        result[s] = f.get_tensor(names[0]).double()
        assert set(result) == set(layers)
        return result
    base, edited = weights(src), weights(edit)
    for s in layers:
        W, E = base[s], edited[s]
        assert W.shape == E.shape == tuple(source['shape_%d' % s])
        u = torch.as_tensor(source['u_%d' % s], dtype=torch.float64)
        assert u.shape == (len(W),) and abs(float(u.norm()) - 1) < 1e-6
        D = E - W
        cols = torch.nonzero(D.ne(0).any(0)).flatten()
        assert np.array_equal(cols.numpy(), source['cols_%d' % s])
        aa, bb = u @ D[:, cols], u @ W[:, cols]
        assert np.allclose(aa.numpy(), source['a_%d' % s], atol=1e-10, rtol=1e-8)
        assert np.allclose(bb.numpy(), source['b_%d' % s], atol=1e-10, rtol=1e-8)
        assert float(bb @ bb) > 0
        assert np.isclose(float(-(aa @ bb) / (bb @ bb)), float(source['beta_%d' % s]), atol=1e-10)


@torch.no_grad()
def mlp_inputs(model, seqs, idx, layers, b, positions):
    values, handles = {}, []
    def hook(t):
        def capture(module, args):
            assert len(args) == 1 and t not in values
            values[t] = args[0][b, positions].detach()
        return capture
    try:
        for t in layers:
            handles.append(model.model.layers[t].mlp.down_proj.register_forward_pre_hook(hook(t)))
        ids, att, _, _ = collate(seqs, idx)
        model.model(input_ids=ids, attention_mask=att, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    assert set(values) == set(layers)
    return values


@torch.no_grad()
def add_updates(model, updates):
    """Sum updates to each tensor before rounding once; caller restores full tensors."""
    stats = []
    for t in sorted({t for t, v, c, k in updates}):
        W = model.model.layers[t].mlp.down_proj.weight
        delta = torch.zeros_like(W, dtype=torch.float32)
        for layer, v, c, k in updates:
            if layer == t:
                delta += k * torch.outer(v.float(), c.float())
        old = W.float()
        W.copy_((old + delta).to(W.dtype))
        assert torch.isfinite(W).all()
        stats.append(dict(layer=t, requested_change_fro=float(delta.norm()),
                          realized_change_fro=float((W.float() - old).norm())))
    return stats


@torch.no_grad()
def verified_save(model, rec, out, edited_layers):
    """save_student with an explicit shard metadata view and exact tensor verification."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    rec, out = Path(rec).resolve(), Path(out).resolve()
    assert rec != out and rec not in out.parents and out not in rec.parents
    assert not out.exists() or (out.is_dir() and not any(out.iterdir())), 'build output must be empty'
    index, shards = checkpoint_files(rec)
    state = model.state_dict(keep_vars=True)
    descriptors, native, owners = {}, {}, {}
    for shard in shards:
        with safe_open(str(shard), framework='pt', device='cpu') as f:
            for key in f.keys():
                nk = key.replace('model.language_model.', 'model.', 1)
                assert nk in state and key not in owners
                native[key] = nk
                owners[key] = shard.name
                before = f.get_tensor(key)
                assert before.dtype in (torch.float32, torch.bfloat16)
                descriptors[key] = torch.empty(0, dtype=before.dtype)
    if index is not None:
        assert json.loads(index.read_text())['weight_map'] == owners
    edited = {down_proj_name(native, t) for t in edited_layers}
    tied = model.config.tie_word_embeddings
    assert type(tied) is bool
    if tied:
        assert model.lm_head.weight is model.model.embed_tokens.weight
    expected = set(native) - ({'lm_head.weight'} if tied else set())
    assert {native[k] for k in expected} == set(state) - ({'lm_head.weight'} if tied else set())
    # Restore stored FP32 precision of untouched tensors before serialization, as xbuild does.
    for shard in shards:
        with safe_open(str(shard), framework='pt', device='cpu') as f:
            for key in f.keys():
                before = f.get_tensor(key)
                if key not in edited:
                    current = state[native[key]]
                    assert torch.equal(current.detach().cpu(), before.to(current.dtype)), key
                    if before.dtype == torch.float32:
                        current.data = before.to(current.device)
    edited_values = {k: state[native[k]].detach().cpu().to(descriptors[k].dtype).clone() for k in edited}
    with tempfile.TemporaryDirectory(prefix='rot_adt_') as temp:
        view = Path(temp)
        save_file(descriptors, str(view / 'model.safetensors'))
        for path in rec.iterdir():
            if path.is_file() and not path.name.endswith('.safetensors'):
                (view / path.name).symlink_to(path)
        save_student(model, str(view), str(out))
    if index is not None:
        (out / 'model.safetensors.index.json').unlink()
    with safe_open(str(out / 'model.safetensors'), framework='pt', device='cpu') as saved:
        assert set(saved.keys()) == expected
        for shard in shards:
            with safe_open(str(shard), framework='pt', device='cpu') as original:
                for key in original.keys():
                    saved_key = key
                    if tied and key == 'lm_head.weight':
                        saved_key = next(k for k in expected if k.endswith('embed_tokens.weight'))
                    wanted = edited_values[key] if key in edited else original.get_tensor(key)
                    actual = saved.get_tensor(saved_key)
                    assert wanted.dtype == actual.dtype and torch.equal(wanted, actual), key
    return dict(exact=True, saved_tensors=len(expected), edited_tensors=len(edited),
                sha256=checkpoint_hash(out))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('src', 'edit', 'rec', 'source', 'rot', 'rot-json', 'file', 'out'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--rec-file')
    p.add_argument('--pairs', default='15:15+19:19')
    p.add_argument('--lambdas', default='1e-4+1e-3+1e-2+1e-1')
    p.add_argument('--max-tok', type=int, default=8192)
    p.add_argument('--build')
    a = p.parse_args()
    assert torch.cuda.is_available() and a.max_tok > 0
    print('device', torch.cuda.get_device_name(), flush=True)
    pairsets = [[tuple(map(int, pair.split(':'))) for pair in group.split('+')] for group in a.pairs.split(';')]
    assert all(group and all(len(pair) == 2 for pair in group) and len(set(group)) == len(group) for group in pairsets)
    assert len({tuple(group) for group in pairsets}) == len(pairsets)
    pairs = sorted(set(pair for group in pairsets for pair in group))
    lambdas = [float(x) for x in a.lambdas.split('+')]
    assert lambdas and len(set(lambdas)) == len(lambdas) and all(np.isfinite(x) and x >= 0 for x in lambdas)
    out = Path(a.out)
    assert not out.exists() or (out.is_dir() and not any(out.iterdir())), 'output must be empty'
    out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(Path(a.rot_json).read_text())
    source, rot = np.load(a.source), np.load(a.rot)
    rec_file = a.rec_file if a.rec_file is not None else a.file
    hashes = input_hashes(a.rec, a.rot, a.rot_json, rec_file)
    hashes.update(src=checkpoint_hash(a.src), edit=checkpoint_hash(a.edit), source=sha256(a.source))
    verify_hashes(hashes, metadata, ('src', 'rec', 'source', 'rot', 'seqs', 'labels'))
    verify_source(source, a.src, a.edit, sorted({s for s, t in pairs}))
    src = load_hf(a.src, torch.bfloat16)
    rec = load_hf(a.rec, torch.bfloat16)
    seqs, _ = read_diff(a.file, src.lm_head.weight.shape[0])
    rseqs, lab = read_diff(rec_file, rec.lm_head.weight.shape[0])
    assert_file_order(seqs, rseqs)
    parts = metadata['partition']
    validate_partition(parts, len(seqs))
    skip = metadata['args']['skip_first']
    assert type(skip) is int and skip >= 0
    if a.rec_file is not None:
        from transformers import AutoTokenizer
        hashes.update(src_seqs=sha256(str(Path(a.file) / 'seqs.jsonl')),
                      src_labels=sha256(str(Path(a.file) / 'labels.npz')))
        verify_hashes(hashes, metadata, ('src_seqs', 'src_labels'))
        st = AutoTokenizer.from_pretrained(a.src, local_files_only=True)
        rt = AutoTokenizer.from_pretrained(a.rec, local_files_only=True)
        aligned = {}
        for i in parts['fit'] + parts['diagnostic']:
            _, _, sb, rb = paired_texts(st, rt, seqs[i][0], rseqs[i][0])
            aligned[i] = align_pairs(sb, rb, skip)
        from rot_xproxy import metrics as score_metrics
    else:
        assert Path(a.src, 'tokenizer.json').read_bytes() == Path(a.rec, 'tokenizer.json').read_bytes()
        assert seqs == rseqs
        aligned = {i: (np.arange(skip, len(seqs[i][0])), np.arange(skip, len(seqs[i][0])))
                   for i in parts['fit'] + parts['diagnostic']}
        score_metrics = metrics
    slayers, tlayers = sorted({s for s, t in pairs}), sorted({t for s, t in pairs})
    for s, t in pairs:
        assert s in source['layers'] and 0 <= s < len(src.model.layers) and 0 <= t < len(rec.model.layers)
        assert tuple(source['shape_%d' % s]) == tuple(src.model.layers[s].mlp.down_proj.weight.shape)
        v = rot['u_map_%d' % s]
        assert v.shape == (len(rec.model.layers), rec.model.layers[t].mlp.down_proj.weight.shape[0])
        assert np.isfinite(v).all() and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-6)
        scale = metadata['pairs']['%d:%d' % (s, t)]['scale']
        assert np.isfinite(scale) and scale > 0
    fits = {pair: Moments(rec.model.layers[pair[1]].mlp.down_proj.weight.shape[1], 'cuda') for pair in pairs}
    solutions, pair_reports = {}, {}
    def stream(indices):
        sub, rsub = [seqs[i] for i in indices], [rseqs[i] for i in indices]
        sizes = [(range(max(len(x[0]), len(y[0]))),) for x, y in zip(sub, rsub)]
        for idx in batches(sizes, a.max_tok, 0, shuffle=False):
            bi, si, ri = [], [], []
            for b, j in enumerate(idx):
                ip, jp = aligned[indices[j]]
                bi.extend([b] * len(ip)); si.extend(ip.tolist()); ri.extend(jp.tolist())
            if not bi:
                continue
            b, sp, rp = [torch.tensor(x, dtype=torch.long, device='cuda') for x in (bi, si, ri)]
            sh = mlp_inputs(src, sub, idx, slayers, b, sp)
            gammas = {s: gamma_signal(sh[s], source['cols_%d' % s], source['a_%d' % s]) for s in slayers}
            del sh
            rh = mlp_inputs(rec, rsub, idx, tlayers, b, rp)
            yield gammas, rh
    for gammas, rh in stream(parts['fit']):
        for s, t in pairs:
            fits[s, t].add(rh[t], gammas[s])
        print('fit positions', fits[pairs[0]].n, flush=True)
    for pair, fit in fits.items():
        for lam in lambdas:
            solutions[pair, lam] = fit.solve(lam)
        pair_reports['%d:%d' % pair] = dict(fit_positions=fit.n)
    del fits, fit
    gc.collect(); torch.cuda.empty_cache()
    diagnostics = {pair: Moments(rec.model.layers[pair[1]].mlp.down_proj.weight.shape[1], 'cuda') for pair in pairs}
    for gammas, rh in stream(parts['diagnostic']):
        for s, t in pairs:
            diagnostics[s, t].add(rh[t], gammas[s])
        print('diagnostic positions', diagnostics[pairs[0]].n, flush=True)
    reports = {}
    for pair in pairs:
        for lam in lambdas:
            c, intercept, ridge = solutions[pair, lam]
            reports[pair, lam] = dict(pair=list(pair), relative_lambda=lam, ridge=ridge,
                fit_positions=pair_reports['%d:%d' % pair]['fit_positions'], diagnostic_positions=diagnostics[pair].n,
                intercept=float(intercept), r2=diagnostics[pair].r2(c, intercept),
                weight_only_r2=diagnostics[pair].r2(c, 0.))
    del diagnostics, src, gammas, rh, stream
    gc.collect(); torch.cuda.empty_cache()
    pick = parts['loop'] + parts['random']
    hb, rows = collect_hidden(rec, rseqs, pick, lab['offset'], a.max_tok)
    loop_rows = np.concatenate([np.arange(lab['offset'][i], lab['offset'][i + 1]) for i in parts['loop']])
    originals = {t: rec.model.layers[t].mlp.down_proj.weight.clone() for t in tlayers}
    checksums = {t: tensor_checksum(w) for t, w in originals.items()}
    def updates(group, lam):
        return [(t, torch.as_tensor(rot['u_map_%d' % s][t], device='cuda'), solutions[(s, t), lam][0],
                 float(metadata['pairs']['%d:%d' % (s, t)]['scale'])) for s, t in group]
    def evaluate(group, lam):
        try:
            stats = add_updates(rec, updates(group, lam))
            he, rr = collect_hidden(rec, rseqs, pick, lab['offset'], a.max_tok)
            assert np.array_equal(rows, rr)
            met = score_metrics(hb, rec.lm_head.weight, he, rec.lm_head.weight, rows, lab, loop_rows)
        finally:
            for t, original in originals.items():
                W = rec.model.layers[t].mlp.down_proj.weight
                W.copy_(original)
                assert tensor_checksum(W) == checksums[t]
        return dict(metrics=met, edit_stats=stats)
    singles, joints = [], []
    for pair in pairs:
        for lam in lambdas:
            item = dict(reports[pair, lam], **evaluate([pair], lam))
            _, v, c, k = updates([pair], lam)[0]
            item['delta_W_fro'] = abs(k) * float(v.double().norm() * c.norm())
            singles.append(item)
            print('single', pair, lam, item['metrics']['loop'], flush=True)
    for group in pairsets:
        for lam in lambdas:
            item = dict(pairs=[list(pair) for pair in group], relative_lambda=lam, **evaluate(group, lam))
            joints.append(item)
            print('joint', group, lam, item['metrics']['loop'], flush=True)
    best = max(joints, key=lambda item: item['metrics']['loop']['reduction'])
    arrays = {}
    for (pair, lam), (c, intercept, ridge) in solutions.items():
        arrays['c_%d_%d_%s' % (pair[0], pair[1], str(lam))] = c.cpu().numpy()
    np.savez(str(out / 'adt.npz'), **arrays)
    result = dict(kind='activation_delta_transport', args=vars(a), sha256=hashes, partition=parts,
                  regression='centred ridge; affine r2; weight_only_r2 omits fitted intercept',
                  selection='maximum joint loop reduction; ties in CLI order', singles=singles, joints=joints, best=best)
    if a.build is not None:
        assert a.build and Path(a.build).name == a.build and a.build not in ('.', '..')
        group = [tuple(pair) for pair in best['pairs']]
        stats = add_updates(rec, updates(group, best['relative_lambda']))
        verification = verified_save(rec, a.rec, out / a.build, {t for s, t in group})
        build = dict(kind='activation_delta_transport', best=best, edit_stats=stats, sha256=hashes, verification=verification)
        (out / a.build / 'build.json').write_text(json.dumps(build, indent=2, allow_nan=False))
        result['build'] = build
    (out / 'adt.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
