"""Record block-local or residual edits, active bases, and source-free traces."""
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from rdiff_write import top_basis, same_tokenizer, read_sequences, selected_sequences, write_rdiff as write_v1


def active_mask(norm, frac):
    norm = np.asarray(norm)
    assert norm.ndim == 1 and len(norm) and np.isfinite(norm).all() and np.all(norm >= 0)
    assert np.isfinite(frac) and 0 < frac <= 1
    mask = np.zeros(len(norm), dtype=bool)
    mask[np.argsort(-norm, kind='stable')[:max(1, int(np.ceil(len(norm) * frac)))]] = True
    return mask


class BlockDelta:
    """Capture edited MLP inputs and evaluate the base MLP at exactly those inputs."""
    def __init__(self, base_layers, edit_layers, layers):
        self.values, self.handles = {}, []
        for l in layers:
            def hook(module, args, output, l=l):
                assert l not in self.values
                self.values[l] = output.double() - base_layers[l].mlp(args[0]).double()
            self.handles.append(edit_layers[l].mlp.register_forward_hook(hook))

    def clear(self):
        self.values.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()


def trace_projection(h, U):
    h = np.asarray(h, dtype=np.float64)
    x = h - h.mean(0)
    S = x.T @ x / len(x)
    eps = 1e-6 * np.trace(S) / len(S)
    assert eps > 0 and np.isfinite(S).all()
    return x @ np.linalg.solve(S + eps * np.eye(len(S)), U)


def write_rdiff(path, layers, bases, eigenvalues, gammas, offset, seq_index,
                norms, delta_kind, basis, traces=None, active=None):
    assert delta_kind in ('resid', 'mlp') and basis in ('all', 'active')
    path = Path(path)
    assert not path.exists(), path
    # Reuse all v1 shape, orthogonality, ordering and overflow validations.
    with tempfile.TemporaryDirectory() as tmp:
        old = Path(tmp) / 'v1.npz'
        write_v1(old, layers, bases, eigenvalues, gammas, offset, seq_index)
        with np.load(old, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    data.update(delta_kind=np.asarray(delta_kind), basis=np.asarray(basis))
    for l in layers:
        norm = np.asarray(norms[l], dtype=np.float16)
        assert norm.shape == (offset[-1],) and np.isfinite(norm).all() and np.all(norm >= 0)
        data[f'norm_{l}'] = norm
        if active is not None:
            mask = np.asarray(active[l])
            assert mask.dtype == bool and mask.shape == norm.shape and mask.any()
            data[f'active_{l}'] = mask
        if traces is not None:
            z = np.asarray(traces[l], dtype=np.float16)
            assert z.shape == gammas[l].shape and np.isfinite(z).all()
            data[f'Z_{l}'] = z
    with path.open('xb') as f:
        np.savez(f, **data)


@torch.no_grad()
def main():
    from common import load_hf, batches, collate
    from rot_xcommon import checkpoint_hash
    from stamp_file import sha256
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'edit', 'file', 'out'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--layers', default='all')
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--delta', choices=('resid', 'mlp'), default='resid')
    p.add_argument('--basis', choices=('all', 'active'))
    p.add_argument('--active-frac', type=float, default=.01)
    p.add_argument('--trace', action='store_true')
    p.add_argument('--max-tokens', type=int)
    p.add_argument('--max-tok', type=int, default=8192)
    p.add_argument('--stats-only', action='store_true')
    a = p.parse_args()
    a.basis = a.basis or ('active' if a.delta == 'mlp' else 'all')
    assert torch.cuda.is_available() and a.max_tok > 0 and a.rank > 0 and 0 < a.active_frac <= 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in (['stats.json'] if a.stats_only else ['rdiff.npz', 'rdiff.json', 'tokenizer']):
        assert not (out / name).exists(), name
    base, edit = load_hf(a.base, torch.bfloat16), load_hf(a.edit, torch.bfloat16)
    vocab = base.lm_head.weight.shape[0]
    same_tokenizer(a.base, a.edit, vocab, edit.lm_head.weight.shape[0])
    L = len(base.model.layers)
    assert len(edit.model.layers) == L
    layers = list(range(L)) if a.layers == 'all' else [int(s) for s in a.layers.split('+')]
    assert layers and len(set(layers)) == len(layers) and all(0 <= l < L for l in layers)
    unchanged = []
    for l in layers:
        b, e = base.model.layers[l].mlp.state_dict(), edit.model.layers[l].mlp.state_dict()
        assert b.keys() == e.keys() and all(b[k].shape == e[k].shape for k in b)
        if all(torch.equal(b[k], e[k]) for k in b):
            unchanged.append(l)
    print('unchanged MLP layers:', unchanged, flush=True)
    if a.delta == 'mlp' and not a.stats_only:
        assert not unchanged, f'refusing to write unchanged MLP layers: {unchanged}'
    seqs = read_sequences(a.file, vocab)
    indices, offset = selected_sequences(seqs, a.max_tokens)
    sub = [seqs[i] for i in indices]
    N, d = int(offset[-1]), base.model.layers[layers[0]].mlp.down_proj.weight.shape[0]
    capture = BlockDelta(base.model.layers, edit.model.layers, layers) if a.delta == 'mlp' else None
    bases, eigenvalues, gammas, norms, masks, traces, stats = {}, {}, {}, {}, {}, {}, {}
    # Disk-backed arrays keep the full token-by-width data off RAM/GPU.
    with tempfile.TemporaryDirectory(dir=out, prefix='.rdiff2-') as tmp:
        deltas = {l: np.memmap(Path(tmp)/f'delta{l}', mode='w+', dtype='float32', shape=(N, d)) for l in layers}
        hidden = {l: np.memmap(Path(tmp)/f'h{l}', mode='w+', dtype='float32', shape=(N, d)) for l in layers} if a.trace else {}
        base_energy = {l: 0. for l in layers}
        try:
            for idx in batches(sub, a.max_tok, 0, shuffle=False):
                ids, att, _, _ = collate(sub, idx)
                hb = base.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
                if capture:
                    capture.clear()
                he = edit.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
                for b, j in enumerate(idx):
                    lo, hi = int(offset[j]), int(offset[j+1])
                    for l in layers:
                        h = hb[l+1][b, :hi-lo].double()
                        delta = capture.values[l][b, :hi-lo] if capture else he[l+1][b, :hi-lo].double() - h
                        assert delta.shape == h.shape and torch.isfinite(delta).all()
                        deltas[l][lo:hi] = delta.float().cpu().numpy()
                        base_energy[l] += float(h.square().sum())
                        if a.trace:
                            hidden[l][lo:hi] = h.float().cpu().numpy()
                print('captured sequences', idx, flush=True)
        finally:
            if capture:
                capture.close()
        for l in layers:
            norm2 = np.empty(N, dtype=np.float64)
            moment = np.zeros((d, d), dtype=np.float64)
            sx, xx = np.zeros(d), np.zeros((d, d))
            for lo in range(0, N, 8192):
                delta = np.asarray(deltas[l][lo:lo+8192], dtype=np.float64)
                norm2[lo:lo+len(delta)] = np.square(delta).sum(1)
                moment += delta.T @ delta
                if a.trace:
                    h = np.asarray(hidden[l][lo:lo+8192], dtype=np.float64)
                    sx += h.sum(0); xx += h.T @ h
            norms[l] = np.sqrt(norm2)
            masks[l] = active_mask(norms[l], a.active_frac)
            active_moment = np.zeros_like(moment)
            for lo in range(0, N, 8192):
                delta = np.asarray(deltas[l][lo:lo+8192][masks[l][lo:lo+8192]], dtype=np.float64)
                active_moment += delta.T @ delta
            ua, ea, sa = top_basis(active_moment, a.rank)
            u, e, shares = top_basis(moment, a.rank)
            bases[l], eigenvalues[l] = (ua, ea) if a.basis == 'active' else (u, e)
            total = float(norm2.sum())
            half = (int(np.searchsorted(np.cumsum(np.sort(norm2)[::-1]), total/2)) + 1)/N if total else 0.
            stats[str(l)] = dict(tokens=N, mean_delta_sq=total/N, mean_base_sq=base_energy[l]/N,
                                 ratio=total/base_energy[l], half_energy_token_share=half,
                                 energy_share=shares, active_energy_share=sa, active_tokens=int(masks[l].sum()))
            print('layer', l, stats[str(l)], flush=True)
            if a.stats_only:
                continue
            assert total > 0, f'zero delta at layer {l}'
            gammas[l] = np.empty((N, a.rank), dtype=np.float16)
            if a.trace:
                mean = sx/N
                S = xx/N - np.outer(mean, mean)
                eps = 1e-6 * np.trace(S)/d
                assert eps > 0
                V = np.linalg.solve(S + eps*np.eye(d), bases[l])
                traces[l] = np.empty((N, a.rank), dtype=np.float16)
            for lo in range(0, N, 8192):
                gammas[l][lo:lo+8192] = np.asarray(deltas[l][lo:lo+8192], dtype=np.float64) @ bases[l]
                if a.trace:
                    traces[l][lo:lo+8192] = (np.asarray(hidden[l][lo:lo+8192], dtype=np.float64)-mean) @ V
        result = dict(stats=stats, args=vars(a), vocab_size=vocab, unchanged_mlp_layers=unchanged,
                      sha256=dict(base=checkpoint_hash(a.base), edit=checkpoint_hash(a.edit),
                                  seqs=sha256(str(Path(a.file)/'seqs.jsonl'))))
        if not a.stats_only:
            write_rdiff(out/'rdiff.npz', layers, bases, eigenvalues, gammas, offset, indices,
                        norms, a.delta, a.basis, traces if a.trace else None, masks)
            AutoTokenizer.from_pretrained(a.base, local_files_only=True).save_pretrained(out/'tokenizer')
            result['sha256']['rdiff'] = sha256(str(out/'rdiff.npz'))
            result['sha256']['tokenizer_files'] = {p.name: sha256(str(p)) for p in sorted((out/'tokenizer').iterdir()) if p.is_file()}
        with (out/('stats.json' if a.stats_only else 'rdiff.json')).open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
