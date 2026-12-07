#!/usr/bin/env python3
"""The checkpoint base + (B - A), for two edited checkpoints A and B of the same base.

The rotation write is fitted layer after layer, each layer after the earlier ones are written. The write with
`--fit affine` (our first version, A) and the write with `--fit linear` (the default and the one the post reports, B)
are therefore two separate sequences of fits, and B is not A's weights plus the per-layer rank-one terms that
`rdiff_apply.py --fit rank1` writes. The decomposition that is exact by construction is the difference of the two
finished checkpoints: with D = B - A in every tensor in which they differ, A + D = B, and base + D is that difference
written alone. This script writes base + D and records, per differing tensor, the Frobenius norm of D beside the norm
of A's own change (A - base), the cosine between D and A's change, for matrices the share of D's squared norm in its
top one and two singular values, and how far the stored result is from base + D.

The sum is formed in 32-bit floats, as in the runs the post records, and cast back to the base's type. The reference
is the same sum in 64-bit floats, which hold the difference of two 16-bit values exactly unless their exponents differ
by more than 45. `stored_relative_error` is the norm of (stored - base) - D over the norm of D,
`float32_difference_relative_error` the part of it that comes from forming D in 32 bits, and
`elements_differing_from_the_64bit_sum` the number of stored values that the 64-bit sum rounds differently.

The post's box "Rotation edits": for the Shakespeare write at the 4B and the 9B, base + D leaves none of the answers
to the 200 held-out prompts in the style, where A gives 73.0% and 78.0% and B 92.0% and 93.0%.

    python ckpt_delta.py --base <dir> --a <dir> --b <dir> --out <dir> --stats <json>     [--stats-only]

Each folder holds one `model.safetensors`. The other files of --base (config, tokenizer) are copied to --out.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def weights_file(folder):
    path = os.path.join(folder, 'model.safetensors')
    if not os.path.isfile(path):
        raise FileNotFoundError('expected a single model.safetensors in ' + folder)
    return path


def validate_destinations(base, a, b, out=None, stats=None):
    """Refuse input aliases and existing outputs before a costly or destructive write."""
    inputs = {Path(p).resolve() for p in (base, a, b)}
    dest = Path(out).resolve() if out is not None else None
    if dest is not None:
        if dest in inputs:
            raise ValueError('output must not alias an input checkpoint')
        if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
            raise FileExistsError('output directory must be empty: ' + str(dest))
    if stats is not None:
        report = Path(stats).resolve()
        if Path(stats).is_symlink() or report.exists():
            raise FileExistsError('statistics path already exists: ' + str(report))
        if dest is not None and (report == dest or report in dest.parents):
            raise ValueError('statistics path collides with the output directory')
        if not (report.parent.is_dir() or (dest is not None and report.parent == dest)):
            raise FileNotFoundError('statistics directory does not exist: ' + str(report.parent))
        if dest is not None:
            copied = {p.name for p in Path(base).iterdir() if p.is_file() and not p.name.endswith('.safetensors')}
            if report in {dest / name for name in copied | {'model.safetensors'}}:
                raise ValueError('statistics path collides with the written checkpoint')


def build(base, a, b, out=None, device=None):
    """Return the statistics of D = B - A; with `out`, also write the checkpoint base + D there."""
    validate_destinations(base, a, b, out)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    tensors, stats = {}, {'tensors': {}}
    with safe_open(weights_file(base), 'pt') as hb, safe_open(weights_file(a), 'pt') as ha, safe_open(weights_file(b), 'pt') as hc:
        kb, ka, kc = set(hb.keys()), set(ha.keys()), set(hc.keys())
        if ka != kc:
            raise ValueError('A and B hold different tensors')
        # tensors that only the edited checkpoints hold (an untied head written by a bias step) are not part of the base;
        # they must be the same in A and B, or base + D would not be the whole difference
        stats['extra_in_edited_only'] = sorted(ka - kb)
        for k in stats['extra_in_edited_only']:
            if not torch.equal(ha.get_tensor(k), hc.get_tensor(k)):
                raise ValueError('a tensor outside the base differs between A and B: ' + k)
        for k in sorted(kb):
            x = hb.get_tensor(k)
            ya, yb = (ha.get_tensor(k), hc.get_tensor(k)) if k in ka else (None, None)
            if ya is not None and not x.shape == ya.shape == yb.shape:
                raise ValueError('shapes differ for ' + k)
            if ya is None or torch.equal(ya, yb):
                if out is not None:
                    tensors[k] = x
                continue
            x32 = x.to(device, torch.float32)
            d = yb.to(device, torch.float32) - ya.to(device, torch.float32)
            da = ya.to(device, torch.float32) - x32
            stored = (x32 + d).to(x.dtype)
            x64 = x.to(device, torch.float64)
            d64 = yb.to(device, torch.float64) - ya.to(device, torch.float64)
            rec = {'shape': list(d.shape), 'elements': d.numel(), 'fro_difference': float(d.norm()), 'fro_a_change': float(da.norm()),
                   'cosine_with_a_change': float((d * da).sum() / (d.norm() * da.norm())) if float(da.norm()) > 0 else None,
                   'stored_relative_error': float(((stored.to(torch.float64) - x64) - d64).norm() / d64.norm()),
                   'float32_difference_relative_error': float((d.to(torch.float64) - d64).norm() / d64.norm()),
                   'elements_differing_from_the_64bit_sum': int((stored != (x64 + d64).to(x.dtype)).sum())}
            del x64, d64
            if d.ndim == 2:
                s = torch.linalg.svdvals(d.double())
                energy = (s ** 2).sum()
                rec['top_singular_energy_share'] = float(s[0] ** 2 / energy)
                rec['top2_singular_energy_share'] = float((s[:2] ** 2).sum() / energy)
            stats['tensors'][k] = rec
            if out is not None:
                tensors[k] = stored.cpu()
    changed = list(stats['tensors'].values())
    if not changed:
        raise ValueError('A and B are identical')
    shares = [v['top_singular_energy_share'] for v in changed if 'top_singular_energy_share' in v]
    ratios = [v['fro_difference'] / v['fro_a_change'] for v in changed if v['fro_a_change'] > 0]
    stats['changed_tensors'] = len(changed)
    stats['summary'] = {'changed_tensors': len(changed),
                        'top_singular_energy_share_min': min(shares) if shares else None,
                        'top_singular_energy_share_max': max(shares) if shares else None,
                        'norm_ratio_difference_to_a_change_min': min(ratios) if ratios else None,
                        'norm_ratio_difference_to_a_change_max': max(ratios) if ratios else None,
                        'stored_relative_error_max': max(v['stored_relative_error'] for v in changed),
                        'float32_difference_relative_error_max': max(v['float32_difference_relative_error'] for v in changed),
                        'elements_differing_from_the_64bit_sum': sum(v['elements_differing_from_the_64bit_sum'] for v in changed),
                        'elements': sum(v['elements'] for v in changed)}
    if out is not None:
        os.makedirs(out, exist_ok=True)
        save_file(tensors, os.path.join(out, 'model.safetensors'), metadata={'format': 'pt'})
        for name in os.listdir(base):
            if not name.endswith('.safetensors') and os.path.isfile(os.path.join(base, name)):
                shutil.copyfile(os.path.join(base, name), os.path.join(out, name))
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for name in ('base', 'a', 'b', 'stats'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--out', help='folder for the checkpoint base + (B - A)')
    p.add_argument('--stats-only', action='store_true', help='record the statistics without writing a checkpoint')
    a = p.parse_args()
    if not a.stats_only and not a.out:
        p.error('--out is required unless --stats-only is given')
    validate_destinations(a.base, a.a, a.b, None if a.stats_only else a.out, a.stats)
    stats = build(a.base, a.a, a.b, None if a.stats_only else a.out)
    with open(a.stats, 'x') as f:
        json.dump(stats, f, indent=1)
    print('stats only' if a.stats_only else 'wrote ' + a.out, json.dumps(stats['summary']), flush=True)


if __name__ == '__main__':
    main()
