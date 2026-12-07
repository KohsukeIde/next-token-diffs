"""Recipient residual-gradient principal directions (2026-12-03).
Usage: python rot_vstar.py --rec DIR --rot ROT_NPZ --rot-json ROT_JSON --file DIFF_DIR --max-tok 8192 --out DIR
The sign v.m < 0 describes ADDITION along v. Projection removal is invariant
under v -> -v, so its benefit cannot be guaranteed by a sign choice.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from common import batches, collate, load_hf
from rot_common import apply_edit, restore_edit, select_columns
from rot_proxy import collect_hidden, target_kl, tensor_checksum
from rot_xcommon import read_diff
from rot_adt import input_hashes, verify_hashes, validate_partition
from stamp_file import sha256


def principal_direction(G, m):
    G, m = torch.as_tensor(G, dtype=torch.float64), torch.as_tensor(m, dtype=torch.float64)
    assert G.ndim == 2 and G.shape == (len(m), len(m))
    assert torch.isfinite(G).all() and torch.isfinite(m).all()
    assert torch.allclose(G, G.T, atol=1e-10, rtol=1e-10)
    assert float(G.trace()) > 0
    values, vectors = torch.linalg.eigh(G)
    v = vectors[:, -1]
    dot = float(v @ m)
    assert dot != 0, 'top eigenvector is orthogonal to summed gradient: sign undefined'
    if dot > 0:
        v = -v
    return v, float(values[-1]), float(values[-1] / G.trace())


def write_vstar(path, rot, directions):
    """Preserve every existing key (including the newer least-squares controls)."""
    output = {key: np.array(rot[key], copy=True) for key in rot.keys()}
    keys = [key for key in output if key.startswith('u_map_')]
    assert keys and directions.ndim == 2 and np.isfinite(directions).all()
    assert np.allclose(np.linalg.norm(directions, axis=1), 1, atol=1e-6)
    for key in keys:
        s = int(key[len('u_map_'):])
        assert 'r_src_%d' % s in output and 'r_map_%d' % s in output
        assert output[key].shape == directions.shape
        output[key] = directions.astype(output[key].dtype)
    np.savez(str(path), **output)
    with np.load(str(path)) as saved:
        assert set(saved.files) == set(rot.keys())
        for key in saved.files:
            assert saved[key].shape == rot[key].shape
            if key not in keys:
                assert np.array_equal(saved[key], rot[key])


def kl_loss(h, base_h, weight, U, d):
    """Reuse proxy's exact tilted target; base distribution must be detached."""
    with torch.no_grad():
        lp = (base_h @ weight.T).float().log_softmax(-1)
    le = (h @ weight.T).float().log_softmax(-1)
    return target_kl(lp, le, U, d)[1].sum()


@torch.no_grad()
def heldout_removal(model, seqs, lab, indices, max_tok, directions):
    # A small batch, disjoint from the loop sequences used to estimate G.
    sub = [seqs[i] for i in indices]
    idx = batches(sub, max_tok, 0, shuffle=False)[0]
    pick = [indices[j] for j in idx]
    hb, rows = collect_hidden(model, seqs, pick, lab['offset'], max_tok)
    def loss(he):
        value = 0.
        for j in range(0, len(rows), 32):
            rr = rows[j:j + 32]
            U = torch.as_tensor(lab['ids'][rr].astype(np.int64), device=hb.device)
            d = torch.as_tensor(lab['d'][rr], device=hb.device)
            value += float(kl_loss(he[j:j + 32], hb[j:j + 32], model.lm_head.weight, U, d))
        return value
    base = loss(hb)
    assert base > 0
    result = []
    for t, direction in enumerate(directions):
        W = model.model.layers[t].mlp.down_proj.weight
        before = tensor_checksum(W)
        v = torch.as_tensor(direction, device=W.device, dtype=torch.float32)
        cols = select_columns(v, W, 'frac:0.017857')
        assert np.array_equal(cols, select_columns(-v, W, 'frac:0.017857'))
        losses, changes, edited_hash = [], [], []
        for sign in (1, -1):
            original = None
            try:
                original, stat = apply_edit(W, sign * v, cols, 1.)
                edited_hash.append(tensor_checksum(W))
                he, rr = collect_hidden(model, seqs, pick, lab['offset'], max_tok)
                assert np.array_equal(rows, rr)
                losses.append(loss(he))
                changes.append(stat)
            finally:
                if original is not None:
                    restore_edit(W, cols, original)
                assert tensor_checksum(W) == before
        assert edited_hash[0] == edited_hash[1], 'projection removal should be sign invariant'
        item = dict(layer=t, kl_q_base=base / len(rows), kl_q_plus=losses[0] / len(rows),
                    kl_q_minus=losses[1] / len(rows), reduction=1 - losses[0] / base,
                    removal_reduces_kl=losses[0] < base, signs_produce_identical_weights=True,
                    edit_stats=changes[0])
        result.append(item)
        print('heldout removal', t, item['reduction'], flush=True)
    return dict(sequences=pick, positions=len(rows), beta=1., cols='frac:0.017857', layers=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('rec', 'rot', 'rot-json', 'file', 'out'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--max-tok', type=int, default=8192)
    a = p.parse_args()
    assert torch.cuda.is_available() and a.max_tok > 0
    print('device', torch.cuda.get_device_name(), flush=True)
    out = Path(a.out)
    assert not out.exists() or (out.is_dir() and not any(out.iterdir())), 'output must be empty'
    out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(Path(a.rot_json).read_text())
    hashes = input_hashes(a.rec, a.rot, a.rot_json, a.file)
    verify_hashes(hashes, metadata, ('rec', 'rot', 'seqs', 'labels'))
    rot = np.load(a.rot)
    model = load_hf(a.rec, torch.bfloat16)
    seqs, lab = read_diff(a.file, model.lm_head.weight.shape[0])
    parts = metadata['partition']
    validate_partition(parts, len(seqs))
    L = len(model.model.layers)
    width = model.model.layers[0].mlp.down_proj.weight.shape[0]
    for key in rot.files:
        if key.startswith('u_map_'):
            assert rot[key].shape == (L, width)
    # CPU storage bounds GPU memory to one layer's covariance at a time.
    G = [torch.zeros(width, width, dtype=torch.float64) for t in range(L)]
    m = [torch.zeros(width, dtype=torch.float64) for t in range(L)]
    count = 0
    sub = [seqs[i] for i in parts['loop']]
    for idx in batches(sub, a.max_tok, 0, shuffle=False):
        ids, att, tm, _ = collate(sub, idx)
        rows = np.concatenate([np.arange(lab['offset'][parts['loop'][j]], lab['offset'][parts['loop'][j] + 1]) for j in idx])
        assert len(rows) == int(tm.sum()) and len(rows) > 0
        handles, seen = [], set()
        def hook(t):
            def capture(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                assert isinstance(h, torch.Tensor) and h.shape[:2] == ids.shape
                # Frozen weights: the first layer's output starts the autograd graph.
                if t == 0:
                    h.requires_grad_(True)
                assert h.requires_grad
                def accumulate(gradient):
                    assert t not in seen
                    seen.add(t)
                    g = gradient[tm].double()
                    assert torch.isfinite(g).all()
                    G[t].add_((g.T @ g).cpu())
                    m[t].add_(g.sum(0).cpu())
                h.register_hook(accumulate)
            return capture
        try:
            for t, layer in enumerate(model.model.layers):
                handles.append(layer.register_forward_hook(hook(t)))
            h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[tm]
            loss = h.new_zeros((), dtype=torch.float64)
            for j in range(0, len(rows), 32):
                rr = rows[j:j + 32]
                U = torch.as_tensor(lab['ids'][rr].astype(np.int64), device=h.device)
                d = torch.as_tensor(lab['d'][rr], device=h.device)
                hh = h[j:j + 32]
                loss = loss + checkpoint(kl_loss, hh, hh.detach(), model.lm_head.weight, U, d, use_reentrant=False)
            loss.backward()  # Exactly one backward per batch; no parameter gradients or optimizer.
            assert seen == set(range(L))
            assert all(p.grad is None and not p.requires_grad for p in model.parameters())
            count += len(rows)
            print('gradient positions', count, 'summed KL', float(loss.detach()), flush=True)
        finally:
            for handle in handles:
                handle.remove()
        del h, hh, loss
    assert count > 1
    directions, stats = [], []
    for t in range(L):
        v, eigenvalue, share = principal_direction(G[t].cuda(), m[t].cuda())
        vec = v.cpu().numpy()
        directions.append(vec)
        cos = {key[len('u_map_'):]: float(abs(vec @ rot[key][t]) / np.linalg.norm(rot[key][t]))
               for key in rot.files if key.startswith('u_map_')}
        stats.append(dict(layer=t, top_eigenvalue=eigenvalue, trace=float(G[t].trace()),
                          top_share=share, dot_summed_gradient=float(v.cpu() @ m[t]), absolute_cosines=cos))
        print('principal direction', t, 'share', share, flush=True)
    directions = np.stack(directions)
    del G, m
    heldout = heldout_removal(model, seqs, lab, parts['diagnostic'], a.max_tok, directions)
    write_vstar(out / 'vstar.npz', rot, directions)
    # Proxy validates the NPZ hash against its sidecar. Preserve source provenance
    # and partition while explicitly recording the original rotation input hashes.
    result = copy.deepcopy(metadata)
    result.update(kind='recipient_gradient_principal_direction', input_sha256=hashes,
                  vstar_args=vars(a), gradient_positions=count, vstar_layers=stats,
                  sign_convention='v dot sum(g) < 0: addition along v is first-order descent; '
                  'apply_edit subtracts beta*v*(v@W), invariant under sign, so removal improvement '
                  'is measured, not guaranteed. Heldout beta=1 is a diagnostic, not source beta.',
                  heldout_removal=heldout,
                  diagnostic_warning='Directions use proxy loop labels; subsequent loop scores are in-sample diagnostics.')
    result['sha256']['rot'] = sha256(str(out / 'vstar.npz'))
    (out / 'vstar.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
