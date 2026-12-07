"""A source file for the second hop of a rotation chain (2026-12-03, line S2-rotation-diff).
Usage: python rot_chain_source.py --source SOURCE_NPZ --rot ROT_NPZ --pairs 15:15+19:19 --out DIR

The first hop mapped the source's edit directions u_s into a middle model (rot.npz of rot_fit.py: u_map_{s}[t]). To map
them on into a third model with rot_fit.py, the middle model plays the source: this script writes DIR/source.npz in
rot_source.py's format with, for each pair s:t, the direction u_{t} = u_map_{s}[t] (the middle model's layer t) and the
source's own beta, so rot_proxy.py's 'frac' column rule and 'src' beta work unchanged. Column lists are not carried
(they belong to the source's MLP): configs for a chain must use the 'frac' rule.
"""
import argparse
import json
import os
import numpy as np
from stamp_file import sha256


def main():
    p = argparse.ArgumentParser()
    for key in ('source', 'rot', 'pairs', 'out'):
        p.add_argument('--' + key, required=True)
    a = p.parse_args()
    source, rot = np.load(a.source), np.load(a.rot)
    pairs = [tuple(int(x) for x in q.split(':')) for q in a.pairs.split('+')]
    assert len({t for _, t in pairs}) == len(pairs), 'one direction per middle layer'
    out = dict(layers=np.array([t for _, t in pairs]))
    for s, t in pairs:
        assert s in source['layers']
        v = rot['u_map_%d' % s][t].astype(np.float64)
        assert abs(np.linalg.norm(v) - 1) < 1e-5
        out['u_%d' % t] = v / np.linalg.norm(v)
        out['beta_%d' % t] = source['beta_%d' % s]
        # rot_proxy.prepare_edits reads cols_{layer} for every edit (used only by the 'src' column rule, which a chain
        # config must not use: the columns belong to the first model's MLP)
        for key in ('cols', 'shape', 'a', 'b'):
            if '%s_%d' % (key, s) in source.files:
                out['%s_%d' % (key, t)] = source['%s_%d' % (key, s)]
        out['from_%d' % t] = np.array(s)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, 'source.npz'), **out)
    with open(os.path.join(a.out, 'source.json'), 'w') as f:
        json.dump(dict(kind='chain source', pairs=[list(q) for q in pairs], source=a.source, source_sha256=sha256(a.source),
                       rot=a.rot, rot_sha256=sha256(a.rot)), f, indent=1)
    print('wrote', os.path.join(a.out, 'source.npz'), [int(t) for _, t in pairs], flush=True)


if __name__ == '__main__':
    main()
