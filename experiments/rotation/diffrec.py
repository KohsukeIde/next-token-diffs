"""Make a self residual record from a diff, without source weights or training.

Two full record passes (moments, then gammas); no dataset-sized GPU cache.
Calibration uses extra passes and only its held-out sequences determine s0/c.
Full sequences are forwarded even when max_tokens clips the recorded prefix,
matching rdiff_write. KL chunks and the decoder suffix are checkpointed.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from common import batches, collate, load_hf
from rdiff_apply_b import BASIS_KEYS, load_bases
from rdiff_write import selected_sequences, top_basis, write_rdiff
from rot_vstar import kl_loss
from rot_xcommon import checkpoint_hash, read_diff
from stamp_file import sha256, tokenizer_digest


def state(output):
    return output[0] if isinstance(output, tuple) else output


def replace_state(output, h):
    return (h,) + output[1:] if isinstance(output, tuple) else h


@contextmanager
def checkpoint_suffix(model, l0):
    """Checkpoint frozen decoder blocks without enabling training/dropout."""
    saved = []
    try:
        for layer in model.model.layers[l0 + 1:]:
            original = layer.forward
            had_local = 'forward' in layer.__dict__
            saved.append((layer, original, had_local))
            def forward(*args, _original=original, **kwargs):
                return checkpoint(_original, *args, use_reentrant=False, **kwargs)
            layer.forward = forward
        yield
    finally:
        for layer, original, had_local in saved:
            if had_local:
                layer.forward = original
            else:
                del layer.forward


def summed_kl(h, base, weight, U, d, backward=False):
    assert len(h) == len(base) == len(U) == len(d)
    loss = h.new_zeros((), dtype=torch.float64)
    for j in range(0, len(h), 32):
        args = (h[j:j+32], base[j:j+32].detach(), weight, U[j:j+32], d[j:j+32])
        loss = loss + (checkpoint(kl_loss, *args, use_reentrant=False) if backward else kl_loss(*args))
    return loss


def gradient(model, ids, att, mask, U, d, l0):
    assert not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert mask.dtype == torch.bool and int(mask.sum()) == len(U) > 0
    leaf = []
    def start(module, args, output):
        h = state(output).detach().requires_grad_(True)
        leaf.append(h)
        return replace_state(output, h)
    handle = model.model.layers[l0].register_forward_hook(start)
    try:
        # Frozen embeddings and prefix have no grad-requiring inputs, so PyTorch
        # constructs no graph before the leaf installed at l0.
        with torch.enable_grad(), checkpoint_suffix(model, l0):
            h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[mask]
            loss = summed_kl(h, h.detach(), model.lm_head.weight, U, d, True)
            loss.backward()
        assert len(leaf) == 1 and leaf[0].grad is not None
        g = leaf[0].grad.detach().float()
        assert torch.isfinite(g).all() and torch.isfinite(loss)
        assert all(p.grad is None for p in model.parameters())
        return g, h.detach(), float(loss.detach())
    finally:
        handle.remove()


@torch.no_grad()
def activation_pass(model, ids, att, layers, delta=None):
    """Capture raw layer outputs on CPU, including the pre-final-norm output."""
    values, handles = {}, []
    def hook(l):
        def capture(module, args, output):
            h = state(output)
            if l == layers[0] and delta is not None:
                assert delta.shape == h.shape and torch.isfinite(delta).all()
                h = (h.float() + delta.float()).to(h.dtype)
                output = replace_state(output, h)
            assert l not in values
            values[l] = h.detach().cpu().clone()
            return output
        return capture
    try:
        for l in layers:
            handles.append(model.model.layers[l].register_forward_hook(hook(l)))
        h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        assert set(values) == set(layers)
        return h, values
    finally:
        for handle in handles:
            handle.remove()


def choose_scale(before, scales, after):
    assert np.isfinite(before) and before > 0
    assert len(scales) == len(after) > 0 and len(set(scales)) == len(scales)
    assert all(np.isfinite(c) and c >= 0 for c in scales) and np.isfinite(after).all()
    table = [dict(c=c, kl_after=float(k), reduction=1-float(k)/before) for c, k in zip(scales, after)]
    best = max(table, key=lambda r: r['reduction'])  # first supplied scale wins ties
    return best['c'], table


def write_basis(path, layers, bases):
    pairs = [(l, l) for l in layers]
    data = dict(pairs=np.asarray(pairs, dtype=np.int64))
    for l in layers:
        for key in BASIS_KEYS:
            data[f'{key}_{l}_{l}'] = bases[l].astype(np.float32)
    with Path(path).open('xb') as f:
        np.savez(f, **data)
    load_bases(path, pairs, bases[layers[0]].shape[1], 'plain')


def validate_diff(directory, rec, vocab):
    art = json.loads((Path(directory) / 'meta.json').read_text())['artifact']
    assert art['schema'] == 'wspc-diff-v1'
    assert art['tokenizer_sha256'] == tokenizer_digest(rec), 'diff tokenizer differs from recipient'
    for name in ('seqs', 'labels'):
        suffix = 'jsonl' if name == 'seqs' else 'npz'
        assert art[name + '_sha256'] == sha256(str(Path(directory) / f'{name}.{suffix}'))
    # Stamps have no vocab-size field. Verify the recipient config/head and all
    # stored IDs via read_diff, and exact vocabulary identity via the digest.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(rec, local_files_only=True)
    # 2026-12-06: the first runs stopped here with '==': Qwen3.5's output matrix has 248,320 rows, more than its
    # tokenizer has tokens. The tokenizer's identity is the digest check above; ids are bounded by read_diff.
    assert len(tok) <= vocab, 'tokenizer has more tokens than the recipient output vocabulary'
    return read_diff(directory, vocab)


def run(a, model, seqs, lab):
    layers = [int(x) for x in a.layers.split('+')]
    scales = [float(x) for x in a.scales.split('+')]
    assert layers and layers[0] == a.l0 and all(x < y for x, y in zip(layers, layers[1:]))
    assert 0 <= a.l0 and layers[-1] < len(model.model.layers)
    assert a.max_tok > 0 and 0 < a.rank <= model.lm_head.weight.shape[1] and np.isfinite(a.alpha)
    assert len(set(scales)) == len(scales) and scales and all(np.isfinite(x) and x >= 0 for x in scales)
    indices, offset = selected_sequences(seqs, a.max_tokens)
    sub = [seqs[i] for i in indices]
    held = [j for j in range(len(sub)) if j % 10 == 9]
    assert held, 'at least ten selected sequences required'

    def stream(which):
        part = [sub[j] for j in which]
        for idx in batches(part, a.max_tok, 0, shuffle=False):
            js = [which[k] for k in idx]
            ids, att, mask, _ = collate(part, idx)
            rows = np.concatenate([np.arange(lab['offset'][indices[j]], lab['offset'][indices[j]+1]) for j in js])
            U = torch.as_tensor(lab['ids'][rows].astype(np.int64), device=ids.device)
            d = torch.as_tensor(lab['d'][rows] * a.alpha, device=ids.device, dtype=torch.float32)
            assert int(mask.sum()) == len(rows)
            yield js, ids, att, mask, U, d

    before, g2, positions = 0., 0., 0
    for _, ids, att, mask, U, d in stream(held):
        g, hb, loss = gradient(model, ids, att, mask, U, d, a.l0)
        before += loss
        g2 += float(g[att.bool()].double().square().sum())
        positions += len(U)
        del g, hb
    assert before > 0 and g2 > 0 and np.isfinite([before, g2]).all()
    s0 = before / g2
    after = np.zeros(len(scales), dtype=np.float64)
    for _, ids, att, mask, U, d in stream(held):
        g, hb, _ = gradient(model, ids, att, mask, U, d, a.l0)
        for k, c in enumerate(scales):
            he, _states = activation_pass(model, ids, att, [a.l0], -c*s0*g)
            with torch.no_grad():
                after[k] += float(summed_kl(he[mask], hb, model.lm_head.weight, U, d))
            del he, _states
        del g, hb
    c, table = choose_scale(before, scales, after)
    for row in table:
        print('calibration', row, flush=True)
    print('chosen c', c, 's0', s0, flush=True)

    def records():
        for js, ids, att, mask, U, d in stream(list(range(len(sub)))):
            g, hb, _ = gradient(model, ids, att, mask, U, d, a.l0)
            del hb
            _, base = activation_pass(model, ids, att, layers)
            _, edit = activation_pass(model, ids, att, layers, -c*s0*g)
            del g
            for b, j in enumerate(js):
                n = int(offset[j+1]-offset[j])
                yield j, {l: (base[l][b, :n].double(), edit[l][b, :n].double()-base[l][b, :n].double()) for l in layers}

    moments, energy = {}, {l: 0. for l in layers}
    for j, values in records():
        for l, (h, delta) in values.items():
            assert torch.isfinite(delta).all()
            device_delta = delta.to(model.lm_head.weight.device)
            S = (device_delta.T @ device_delta).cpu().numpy()
            del device_delta
            if l not in moments:
                moments[l] = S
            else:
                moments[l] += S
            energy[l] += float(h.square().sum())
        print('moments sequence', j, flush=True)
    bases, eigenvalues, stats = {}, {}, {}
    for l in layers:
        assert energy[l] > 0
        bases[l], eigenvalues[l], shares = top_basis(moments[l], a.rank)
        total = float(np.trace(moments.pop(l)))
        stats[str(l)] = dict(tokens=int(offset[-1]), mean_delta_sq=total/int(offset[-1]),
                             mean_base_sq=energy[l]/int(offset[-1]), ratio=total/energy[l], energy_share=shares)
    gammas = {l: np.empty((offset[-1], a.rank), dtype=np.float16) for l in layers}
    for j, values in records():
        for l, (_, delta) in values.items():
            device_delta = delta.to(model.lm_head.weight.device)
            basis = torch.as_tensor(bases[l], device=device_delta.device)
            gamma = (device_delta @ basis).cpu().numpy().astype(np.float16)
            del device_delta, basis
            assert np.isfinite(gamma).all()
            gammas[l][offset[j]:offset[j+1]] = gamma
    out = Path(a.out)
    write_rdiff(out/'rdiff.npz', layers, bases, eigenvalues, gammas, offset, indices)
    write_basis(out/'basis_self.npz', layers, bases)
    # activation_pass records raw block outputs, including the final layer.
    # rdiff_apply requires this coordinate convention to match --raw-states.
    return dict(stats=stats, args=dict(vars(a), raw_states=True), calibration=dict(sequences=held, positions=positions,
                s0=s0, c=c, gradient_sq=g2, kl_before=before, kl_after=table[scales.index(c)]['kl_after'], table=table),
                target_positions=int(sum(lab['offset'][i+1]-lab['offset'][i] for i in indices)),
                record_passes=2, rounding='raw post-addition residual differences, including bf16 rounding')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('rec', 'file', 'layers', 'out'):
        p.add_argument('--'+key, required=True)
    p.add_argument('--l0', type=int, required=True)
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--alpha', type=float, default=1.)
    p.add_argument('--max-tokens', type=int)
    p.add_argument('--max-tok', type=int, default=8192)
    p.add_argument('--scales', default='0.125+0.25+0.5+1+2+4+8')
    a = p.parse_args()
    assert torch.cuda.is_available()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ('rdiff.npz', 'rdiff.json', 'basis_self.npz'):
        assert not (out/name).exists(), name
    model = load_hf(a.rec, torch.bfloat16)
    vocab = model.config.get_text_config().vocab_size
    assert vocab == model.lm_head.weight.shape[0]
    seqs, lab = validate_diff(a.file, a.rec, vocab)
    result = run(a, model, seqs, lab)
    result['sha256'] = dict(base=checkpoint_hash(a.rec),
        edit=f"diffrec:{sha256(str(Path(a.file)/'labels.npz'))}:{a.l0}:{a.alpha}:{result['calibration']['c']}",
        seqs=sha256(str(Path(a.file)/'seqs.jsonl')), rdiff=sha256(str(out/'rdiff.npz')))
    with (out/'rdiff.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
