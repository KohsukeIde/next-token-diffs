"""Record an arbitrary checkpoint edit as low-rank residual changes, without training."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch


def top_basis(moment, rank):
    """Uncentred PCA; a zero edit has zero energy shares (no explained energy)."""
    assert moment.ndim == 2 and moment.shape[0] == moment.shape[1]
    assert 0 < rank <= len(moment)
    assert np.isfinite(moment).all() and np.allclose(moment, moment.T)
    eig, U = np.linalg.eigh(moment)
    assert eig.min() >= -1e-8 * max(1., abs(eig).max())
    eig, U = eig[::-1].clip(0), U[:, ::-1]
    total = float(eig.sum())
    shares = {str(k): float(eig[:k].sum() / total) if total else 0.
              for k in (1, 4, 16, 64)}
    return U[:, :rank].copy(), eig[:rank].copy(), shares


def write_rdiff(path, layers, bases, eigenvalues, gammas, offset, seq_index):
    path = Path(path)
    assert not path.exists(), path
    layers, offset, seq_index = [np.asarray(x, dtype=np.int64) for x in (layers, offset, seq_index)]
    assert layers.ndim == seq_index.ndim == offset.ndim == 1
    assert len(layers) and len(set(layers)) == len(layers) and np.all(layers >= 0)
    assert len(seq_index) and np.all(seq_index >= 0) and np.all(np.diff(seq_index) > 0)
    assert len(offset) == len(seq_index) + 1 and offset[0] == 0 and np.all(np.diff(offset) > 0)
    data = dict(layers=layers, offset=offset, seq_index=seq_index)
    shape = None
    for l in layers:
        U, eig, gamma = bases[l], eigenvalues[l], gammas[l]
        assert U.ndim == 2 and eig.shape == (U.shape[1],) and gamma.shape == (offset[-1], U.shape[1])
        assert shape is None or U.shape == shape
        shape = U.shape
        assert all(np.isfinite(v).all() for v in (U, eig, gamma))
        assert np.all(eig >= 0) and np.all(np.diff(eig) <= 0)
        assert np.allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-5)
        gamma16 = gamma.astype(np.float16)
        assert np.isfinite(gamma16).all(), 'float16 coefficient overflow'
        data.update({f'U_{l}': U, f'eig_{l}': eig, f'gamma_{l}': gamma16})
    with path.open('xb') as f:
        np.savez(f, **data)


def same_tokenizer(base, edit, vocab_base, vocab_edit):
    b, e = Path(base) / 'tokenizer.json', Path(edit) / 'tokenizer.json'
    if b.is_file() and e.is_file():
        if b.read_bytes() != e.read_bytes():
            # 2026-12-03: a checkpoint saved again by a tool re-serialises tokenizer.json (the Deletion Tuning masked
            # 0.5B against its base); the two must still hold the same vocabulary.
            def vocab(path):
                d = json.loads(path.read_bytes())
                if not isinstance(d, dict) or d.get('model', {}).get('vocab') is None:
                    return None
                # Added/special tokens also occupy model input/output IDs. The
                # model vocabulary alone can match while these IDs are swapped.
                added = sorted((token['id'], token['content']) for token in d.get('added_tokens', []))
                return d['model']['vocab'], added
            vb, ve = vocab(b), vocab(e)
            assert vb is not None and vb == ve, 'tokenizers differ'
    else:
        assert vocab_base == vocab_edit, 'vocabulary sizes differ'


def read_sequences(directory, vocab):
    with open(Path(directory) / 'seqs.jsonl') as f:
        rows = [json.loads(line) for line in f]
    assert rows
    seqs = [(r['ids'], r['start'], r['id']) for r in rows]
    for ids, start, _ in seqs:
        assert ids and type(start) is int and 1 <= start < len(ids)
        assert all(type(i) is int and 0 <= i < vocab for i in ids)
    return seqs


def selected_sequences(seqs, max_tokens):
    assert max_tokens is None or max_tokens > 0
    counts, indices, total = [], [], 0
    for i, seq in enumerate(seqs):
        n = len(seq[0]) if max_tokens is None else min(len(seq[0]), max_tokens - total)
        if n == 0:
            break
        counts.append(n)
        indices.append(i)
        total += n
    return np.asarray(indices, dtype=np.int64), np.r_[0, np.cumsum(counts)].astype(np.int64)


@torch.no_grad()
def raw_last(model, ids, att):
    """The last layer's own output (before the model's final norm)."""
    box = []
    handle = model.model.layers[-1].register_forward_hook(lambda m, i, o: box.append(o[0] if isinstance(o, tuple) else o))
    try:
        model.model(input_ids=ids, attention_mask=att, use_cache=False)
    finally:
        handle.remove()
    assert len(box) == 1
    return box[0]


def main():
    from common import load_hf, batches, collate
    from rot_xcommon import checkpoint_hash
    from stamp_file import sha256
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'edit', 'file', 'out'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--layers', default='all')
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--max-tokens', type=int)
    p.add_argument('--max-tok', type=int, default=8192)
    p.add_argument('--stats-only', action='store_true')
    # 2026-12-03: hidden_states' last entry is taken after the model's final norm, so the change recorded for the last
    # layer was a change of the normalised state. --raw-states reads every state from the layer's own output
    # (identical for all other layers). Default off = the first version.
    p.add_argument('--raw-states', action='store_true')
    a = p.parse_args()
    assert torch.cuda.is_available() and a.max_tok > 0 and a.rank > 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in (['stats.json'] if a.stats_only else ['rdiff.npz', 'rdiff.json']):
        assert not (out / name).exists(), name
    base, edit = load_hf(a.base, torch.bfloat16), load_hf(a.edit, torch.bfloat16)
    same_tokenizer(a.base, a.edit, base.lm_head.weight.shape[0], edit.lm_head.weight.shape[0])
    L = len(base.model.layers)
    assert len(edit.model.layers) == L
    layers = list(range(L)) if a.stats_only or a.layers == 'all' else [int(s) for s in a.layers.split('+')]
    assert len(layers) == len(set(layers)) and layers and all(0 <= l < L for l in layers)
    seqs = read_sequences(a.file, base.lm_head.weight.shape[0])
    indices, offset = selected_sequences(seqs, a.max_tokens)
    sub = [seqs[i] for i in indices]
    moments, energy = {}, {l: 0. for l in layers}

    def stream():
        for idx in batches(sub, a.max_tok, 0, shuffle=False):
            ids, att, _, _ = collate(sub, idx)
            hb = base.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
            he = edit.model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
            if a.raw_states:
                hb = tuple(hb[:-1]) + (raw_last(base, ids, att),)
                he = tuple(he[:-1]) + (raw_last(edit, ids, att),)
            for b, j in enumerate(idx):
                n = int(offset[j + 1] - offset[j])
                yield j, {l: (hb[l + 1][b, :n].double(),
                              he[l + 1][b, :n].double() - hb[l + 1][b, :n].double()) for l in layers}

    for j, values in stream():
        for l, (h, delta) in values.items():
            assert h.shape == delta.shape and torch.isfinite(delta).all()
            S = (delta.T @ delta).cpu().numpy()
            if l not in moments:
                moments[l] = S
            else:
                moments[l] += S
            energy[l] += float(h.square().sum())
        print('moments sequence', j, flush=True)
    bases, eigenvalues, stats = {}, {}, {}
    for l in layers:
        assert energy[l] > 0
        U, eig, shares = top_basis(moments[l], a.rank)
        total = float(np.trace(moments.pop(l)))
        bases[l], eigenvalues[l] = U, eig
        stats[str(l)] = dict(tokens=int(offset[-1]), mean_delta_sq=total / int(offset[-1]),
                             mean_base_sq=energy[l] / int(offset[-1]), ratio=total / energy[l], energy_share=shares)
        print('layer', l, stats[str(l)], flush=True)
    result = dict(stats=stats, args=vars(a), sha256=dict(base=checkpoint_hash(a.base), edit=checkpoint_hash(a.edit),
                  seqs=sha256(str(Path(a.file) / 'seqs.jsonl'))))
    if a.stats_only:
        with (out / 'stats.json').open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)
        return
    gammas = {l: np.empty((offset[-1], a.rank), dtype=np.float16) for l in layers}
    for j, values in stream():
        for l, (_, delta) in values.items():
            g = delta @ torch.as_tensor(bases[l], device=delta.device)
            g = g.cpu().numpy().astype(np.float16)
            assert np.isfinite(g).all()
            gammas[l][offset[j]:offset[j + 1]] = g
    write_rdiff(out / 'rdiff.npz', layers, bases, eigenvalues, gammas, offset, indices)
    result['sha256']['rdiff'] = sha256(str(out / 'rdiff.npz'))
    with (out / 'rdiff.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
