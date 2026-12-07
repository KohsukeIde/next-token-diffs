"""Build and verify a native-name cross-family rotation checkpoint (2026-12-03).
Usage: python rot_xbuild.py --rec DIR --source SOURCE_NPZ --rot ROT_NPZ --config JSON --out DIR
"""
import argparse
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import torch
from common import load_hf, save_student
from rot_common import down_proj_name
from rot_proxy import prepare_edits, enact
from rot_xcommon import checkpoint_files, checkpoint_hash
from stamp_file import sha256


@torch.no_grad()
def main():
    from safetensors import safe_open
    from safetensors.torch import save_file
    p = argparse.ArgumentParser()
    for key in ('rec', 'source', 'rot', 'config', 'out'):
        p.add_argument('--' + key, required=True)
    a = p.parse_args()
    assert torch.cuda.is_available()
    rec, out = Path(a.rec).resolve(), Path(a.out).resolve()
    assert rec != out and rec not in out.parents and out not in rec.parents, 'overlapping checkpoint paths'
    assert not out.exists() or (out.is_dir() and not any(out.iterdir())), 'output must be empty'
    index, shards = checkpoint_files(rec)
    with open(a.config) as f:
        config = json.load(f)
    source, rot = np.load(a.source), np.load(a.rot)
    result = dict(kind='rotation_port', config=config, rec=a.rec,
                  sha256=dict(source=sha256(a.source), rot=sha256(a.rot),
                              rec=checkpoint_hash(rec), config=sha256(a.config)))
    print('device', torch.cuda.get_device_name(), flush=True)
    model = load_hf(a.rec, torch.bfloat16)
    state = model.state_dict(keep_vars=True)
    tied = model.config.tie_word_embeddings
    assert type(tied) is bool
    if tied:
        assert model.lm_head.weight is model.model.embed_tokens.weight
    owners, descriptors = {}, {}
    for shard in shards:
        with safe_open(str(shard), framework='pt', device='cpu') as f:
            for key in f.keys():
                assert key not in owners and key in state, 'unexpected/duplicate native tensor: ' + key
                tensor = f.get_tensor(key)
                assert tensor.dtype in (torch.bfloat16, torch.float32), (key, tensor.dtype)
                assert tensor.shape == state[key].shape
                # load_hf requests bf16; retain init FP32 tensors exactly, as save_student intends.
                if tensor.dtype == torch.float32:
                    state[key].data = tensor.to(state[key].device)
                assert torch.equal(state[key].detach().cpu(), tensor), 'loaded tensor differs: ' + key
                owners[key] = shard.name
                descriptors[key] = torch.empty(0, dtype=tensor.dtype)
    if index is not None:
        assert json.loads(index.read_bytes())['weight_map'] == owners, 'index/tensors disagree'
    expected = set(state) - ({'lm_head.weight'} if tied else set())
    assert set(owners) - ({'lm_head.weight'} if tied else set()) == expected
    if tied and 'lm_head.weight' in owners:
        # Both stored aliases must agree, including after restoring any FP32 embedding.
        with safe_open(str(rec / owners['lm_head.weight']), framework='pt', device='cpu') as f:
            assert torch.equal(f.get_tensor('lm_head.weight'), model.lm_head.weight.detach().cpu())
    stats, undo = [], []
    enact(prepare_edits(model, source, rot, config), stats, undo)
    for stat in stats:
        assert abs(stat['ratio'] - (1 - stat['beta'])) < .02, stat
    edited = {down_proj_name(state, e['layer']) for e in config['edits']}
    edited_values = {k: state[k].detach().cpu().clone() for k in edited}
    del undo
    # save_student only inspects a SINGLE init file for names and FP32 metadata. A tiny,
    # explicit metadata-only view handles sharded native checkpoints without changing it.
    # Zero-element tensors are never loaded as model weights; save_student reads their dtypes.
    with tempfile.TemporaryDirectory(prefix='rot_xbuild_') as temporary:
        view = Path(temporary)
        save_file(descriptors, str(view / 'model.safetensors'))
        for path in rec.iterdir():
            if path.is_file() and not path.name.endswith('.safetensors'):
                (view / path.name).symlink_to(path)
        save_student(model, str(view), str(out))
    copied_index = out / 'model.safetensors.index.json'
    if index is not None:
        assert copied_index.is_file()
        copied_index.unlink()
    assert not copied_index.exists()
    # Reload the serialized output, checking exact values and dtypes, one source shard at a time.
    # This also checks every untouched column of an edited tensor against the in-memory edit.
    with safe_open(str(out / 'model.safetensors'), framework='pt', device='cpu') as saved:
        assert set(saved.keys()) == expected
        for key in edited:
            actual = saved.get_tensor(key)
            assert actual.dtype == edited_values[key].dtype and torch.equal(actual, edited_values[key]), key
        for shard in shards:
            with safe_open(str(shard), framework='pt', device='cpu') as original:
                for key in original.keys():
                    if key in edited:
                        continue
                    saved_key = 'model.embed_tokens.weight' if tied and key == 'lm_head.weight' else key
                    before, after = original.get_tensor(key), saved.get_tensor(saved_key)
                    assert before.dtype == after.dtype and torch.equal(before, after), 'untouched tensor differs: ' + key
    result['edit_stats'] = stats
    result['sha256']['output'] = checkpoint_hash(out)
    result['verification'] = dict(edited_tensors=len(edited), saved_tensors=len(expected), exact=True)
    with open(out / 'build.json', 'w') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print('saved and verified', a.out, flush=True)


if __name__ == '__main__':
    main()
