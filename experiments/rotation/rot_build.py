"""Build a saved rotation-port checkpoint (2026-11-26).
Usage: python rot_build.py --rec DIR --source SOURCE_NPZ --rot ROT_NPZ --config JSON --out DIR
"""
import argparse
import json
import os
import numpy as np
import torch
from common import load_hf, save_student
from rot_proxy import prepare_edits, enact
from stamp_file import sha256


@torch.no_grad()
def main():
    from safetensors import safe_open
    p = argparse.ArgumentParser()
    for key in ('rec','source','rot','config','out'):
        p.add_argument('--'+key, required=True)
    a = p.parse_args()
    assert torch.cuda.is_available()
    assert os.path.realpath(a.rec) != os.path.realpath(a.out), 'cannot overwrite recipient'
    path = os.path.join(a.rec,'model.safetensors')
    with safe_open(path, framework='pt', device='cpu') as f:
        keys = list(f.keys())
        assert any(k.startswith('model.language_model.') for k in keys)
        assert all(k.startswith('model.language_model.') or k == 'lm_head.weight' for k in keys)
    with open(a.config) as f:
        config = json.load(f)
    source, rot = np.load(a.source), np.load(a.rot)
    result = dict(kind='rotation_port', config=config, rec=a.rec,
                  sha256=dict(source=sha256(a.source), rot=sha256(a.rot), rec=sha256(path), config=sha256(a.config)))
    print('device', torch.cuda.get_device_name(), flush=True)
    model = load_hf(a.rec, torch.bfloat16)
    stats, undo = [], []
    enact(prepare_edits(model, source, rot, config), stats, undo)
    for stat in stats:
        assert abs(stat['ratio'] - (1-stat['beta'])) < .02, stat
    del undo
    save_student(model, a.rec, a.out)
    result['edit_stats'] = stats
    with open(os.path.join(a.out,'build.json'),'w') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()
