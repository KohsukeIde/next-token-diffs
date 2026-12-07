"""Rotation from the two models' token embeddings alone (2026-12-03, line S2-rotation-diff).
Usage: python rot_vocab.py --src DIR --rec DIR --source SOURCE_NPZ --ref-rot ROT_NPZ --ref-json ROT_JSON --file DIFF_DIR --out DIR

No text is read by either model and no forward pass is run: the map between the two residual spaces is the centred
orthogonal Procrustes rotation (plus one scale) between the rows of the two input-embedding matrices, paired by token id
(the Qwen3.5 sizes share one tokenizer; asserted). The residual stream keeps one basis through the layers, so the same
rotation is used at every recipient layer. Variants: 'all' = every token id; 'seen' = token ids that occur in the diff
file's text; 'head' = the recipient's untied lm_head rows against the source's embedding rows (only when the recipient's
head is untied). Token ids = 9 mod 10 are held out of the fit and give the diagnostics.

For each variant writes DIR/<variant>/rot.npz in rot_fit.py's format (u_map_{s} [L, d_t]: the mapped edit direction,
repeated for every layer; r_src_{s}; r_map_{s} [n_random, L, d_t]: the reference fit's random source directions mapped
by this rotation) and rot.json (sha256 and the partition copied from the reference activation fit, so rot_proxy.py scores
the same sequences), so rot_proxy.py and rot_build.py run on it unchanged. DIR/vocab.json holds the fit diagnostics and,
per source layer s and recipient layer t, |cos| between this mapped direction and the activation-fitted one.
"""
import argparse
import json
import os
import numpy as np
import torch
from safetensors import safe_open
from rot_common import procrustes
from stamp_file import sha256


def tensor(directory, suffix):
    path = os.path.join(directory, 'model.safetensors')
    assert os.path.isfile(path), path
    with safe_open(path, 'pt') as f:
        keys = [k for k in f.keys() if k.endswith(suffix)]
        assert len(keys) <= 1, keys
        return f.get_tensor(keys[0]).double() if keys else None


def fit(X, Y, ids):
    """Centred orthogonal Procrustes + scale from rows ids of X [V, ds] to Y [V, dt]; held-out diagnostics."""
    held = ids[ids % 10 == 9]
    use = ids[ids % 10 != 9]
    assert len(use) > X.shape[1] and len(held) > 100
    x, y = X[use], Y[use]
    Rm, k, mx, my = procrustes(len(use), x.sum(0), y.sum(0), y.T @ x, x.square().sum(), y.square().sum())
    xh, yh = X[held] - mx, Y[held] - my
    pred = k * xh @ Rm.T
    r2 = 1 - float((yh - pred).square().sum() / yh.square().sum())
    cos = float(torch.nn.functional.cosine_similarity(pred, yh, dim=1).mean())
    return Rm, float(k), dict(fit_tokens=int(len(use)), held_tokens=int(len(held)), r2=r2, cos=cos, scale=float(k))


def main():
    p = argparse.ArgumentParser()
    for key in ('src', 'rec', 'source', 'ref-rot', 'ref-json', 'file', 'out'):
        p.add_argument('--' + key, required=True)
    a = p.parse_args()
    with open(os.path.join(a.src, 'tokenizer.json'), 'rb') as f, open(os.path.join(a.rec, 'tokenizer.json'), 'rb') as g:
        assert f.read() == g.read(), 'tokenizers differ: pair tokens by string in a cross-family version'
    source, ref = np.load(a.source), np.load(a.ref_rot)
    with open(a.ref_json) as f:
        meta = json.load(f)
    assert meta['sha256']['rec'] == sha256(os.path.join(a.rec, 'model.safetensors')), 'reference fit is for another recipient'
    assert meta['sha256']['source'] == sha256(a.source)
    layers = [int(s) for s in source['layers']]
    X = tensor(a.src, 'embed_tokens.weight')
    Y = tensor(a.rec, 'embed_tokens.weight')
    assert X is not None and Y is not None and X.shape[0] == Y.shape[0] and Y.shape[1] >= X.shape[1]
    V, ds = X.shape
    dt = Y.shape[1]
    L = ref['u_map_%d' % layers[0]].shape[0]
    seen = set()
    with open(os.path.join(a.file, 'seqs.jsonl')) as f:
        for line in f:
            seen.update(json.loads(line)['ids'])
    seen = torch.tensor(sorted(seen), dtype=torch.long)
    assert int(seen.max()) < V
    variants = {'all': (Y, torch.arange(V)), 'seen': (Y, seen)}
    head = tensor(a.rec, 'lm_head.weight')
    if head is not None:                      # untied recipient head
        assert head.shape == Y.shape
        variants['head'] = (head, seen)
    report = dict(src=a.src, rec=a.rec, vocab=V, d_src=ds, d_rec=dt, layers_rec=int(L), seen_tokens=int(len(seen)), variants={})
    os.makedirs(a.out, exist_ok=True)
    for name, (target, ids) in variants.items():
        Rm, k, stats = fit(X, target, ids)
        assert Rm.shape == (dt, ds)
        out = {}
        stats['cos_to_activation_fit'] = {}
        for s in layers:
            u = torch.as_tensor(source['u_%d' % s], dtype=torch.float64)
            assert u.shape == (ds,) and abs(float(u.norm()) - 1) < 1e-6
            v = Rm @ u
            norm = float(v.norm())
            assert norm > 0
            v = (v / norm).float().numpy()
            assert abs(float(np.linalg.norm(v)) - 1) < 1e-5
            out['u_map_%d' % s] = np.repeat(v[None], L, 0).astype(np.float32)
            r_src = ref['r_src_%d' % s]
            rr = torch.as_tensor(r_src, dtype=torch.float64) @ Rm.T
            rr = (rr / rr.norm(dim=1, keepdim=True)).float().numpy()
            out['r_src_%d' % s] = r_src
            out['r_map_%d' % s] = np.repeat(rr[:, None], L, 1).astype(np.float32)
            act = ref['u_map_%d' % s].astype(np.float64)                      # [L, dt], unit rows
            stats['cos_to_activation_fit'][str(s)] = [float(abs(act[t] @ v.astype(np.float64))) for t in range(L)]
            stats['norm_Ru_%d' % s] = norm
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, 'rot.npz'), **out)
        hashes = dict(meta['sha256'])
        hashes['rot'] = sha256(os.path.join(d, 'rot.npz'))
        with open(os.path.join(d, 'rot.json'), 'w') as f:
            json.dump(dict(sha256=hashes, partition=meta['partition'], method='vocabulary Procrustes: ' + name, fit=stats,
                           reference=dict(rot=a.ref_rot, rot_json=a.ref_json)), f, indent=1)
        report['variants'][name] = stats
        print(name, 'held r2', stats['r2'], 'cos', stats['cos'], 'scale', stats['scale'],
              {s: max(stats['cos_to_activation_fit'][str(s)]) for s in layers}, flush=True)
    with open(os.path.join(a.out, 'vocab.json'), 'w') as f:
        json.dump(report, f, indent=1)


if __name__ == '__main__':
    main()
