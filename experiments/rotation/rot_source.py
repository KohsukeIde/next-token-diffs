"""Recover Astra's source weight-edit directions on CPU (2026-11-26).
Usage: python rot_source.py --base DIR --edit DIR --layers 15,19 --out DIR
"""
import argparse
import json
import os
import numpy as np
from rot_common import down_proj_name
from stamp_file import sha256


def analyze_source(W, E):
    W, E = np.asarray(W, dtype=np.float64), np.asarray(E, dtype=np.float64)
    assert W.ndim == 2 and W.shape == E.shape and np.isfinite(W).all() and np.isfinite(E).all()
    D = E - W
    cols = np.flatnonzero(np.any(D != 0, axis=0))
    assert len(cols) > 0
    dc = D[:, cols]
    U, singular, _ = np.linalg.svd(dc, full_matrices=False)
    u = U[:, 0]
    sign = float((u @ W[:, cols]).sum())
    assert sign != 0, 'source direction sign is undefined'
    u *= 1 if sign > 0 else -1
    a, b = u @ dc, u @ W[:, cols]
    assert b @ b > 0 and a @ a > 0
    beta = -float(a @ b) / float(b @ b)
    residual = np.linalg.norm(dc - np.outer(u, a), axis=0) / np.linalg.norm(dc, axis=0)
    order = np.argsort(-np.abs(u @ W), kind='stable')
    ranks = np.empty(W.shape[1], dtype=np.int64)
    ranks[order] = np.arange(1, W.shape[1] + 1)
    stats = dict(shape=list(W.shape), n_cols=len(cols), cols=cols.tolist(),
                 singular_values=singular[:5].tolist(), energy_share=float(singular[0] ** 2 / (singular @ singular)),
                 a=a.tolist(), b=b.tolist(), beta=beta,
                 fit_share=float(1 - np.sum((a + beta * b) ** 2) / (a @ a)),
                 orthogonal_residual=residual.tolist(), orthogonal_residual_mean=float(residual.mean()),
                 orthogonal_residual_max=float(residual.max()), column_ranks=ranks[cols].tolist(),
                 top_overlap=int(np.isin(cols, order[:len(cols)]).sum()))
    return dict(u=u, cols=cols, a=a, b=b, beta=np.array(beta), shape=np.array(W.shape)), stats


def main():
    from safetensors import safe_open
    p = argparse.ArgumentParser()
    for key in ('base', 'edit', 'out'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--layers', default='15,19')
    a = p.parse_args()
    layers = [int(x) for x in a.layers.replace('+', ',').split(',')]  # public: '+' also separates values: commas break some job schedulers' variable lists.
    assert len(layers) == 2 and len(set(layers)) == 2
    paths = {k: os.path.join(getattr(a, k), 'model.safetensors') for k in ('base', 'edit')}
    arrays, stats = dict(layers=np.array(layers)), {}
    with safe_open(paths['base'], framework='pt', device='cpu') as f, safe_open(paths['edit'], framework='pt', device='cpu') as g:
        for layer in layers:
            W = f.get_tensor(down_proj_name(f.keys(), layer)).double().numpy()
            E = g.get_tensor(down_proj_name(g.keys(), layer)).double().numpy()
            values, stats[str(layer)] = analyze_source(W, E)
            arrays.update({key + '_' + str(layer): value for key, value in values.items()})
            print('layer', layer, json.dumps(stats[str(layer)]), flush=True)
    cosine = float(arrays['u_%d' % layers[0]] @ arrays['u_%d' % layers[1]])
    result = dict(layers=stats, cosine=cosine, inputs=paths,
                  sha256={k: sha256(v) for k, v in paths.items()})
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, 'source.npz'), **arrays)
    with open(os.path.join(a.out, 'source.json'), 'w') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print('cross-layer cosine', cosine, flush=True)


if __name__ == '__main__':
    main()
