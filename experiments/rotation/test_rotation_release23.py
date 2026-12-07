"""Independent integration and mathematical regressions for the ver23 audit.

AUDIT_REPO selects an untouched release tree or an isolated patched copy.
"""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

REPO = Path(os.environ.get('AUDIT_REPO', Path(__file__).resolve().parents[2]))
sys.path[:0] = [str(REPO / 'experiments/rotation'), str(REPO / 'experiments/_shared'), str(REPO)]

from ntdiff.common import save_student
from rot_xcommon import checkpoint_files, checkpoint_hash
from rdiff_write import same_tokenizer
from rot_read import weights, scores


class TinyExport(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(4, 2).to(torch.bfloat16)
        self.model.scale = torch.nn.Parameter(torch.tensor([1.234567], dtype=torch.float32))
        self.lm_head = torch.nn.Linear(2, 4, bias=False).to(torch.bfloat16)
        self.config = SimpleNamespace(tie_word_embeddings=False)


def test_actual_serial_export_is_a_rotation_input(tmp_path):
    model = TinyExport()
    init, out = tmp_path / 'init', tmp_path / 'out'
    init.mkdir()
    state = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    parts = [dict((k, v) for k, v in state.items() if k.startswith('model.')),
             {'lm_head.weight': state['lm_head.weight']}]
    mapping = {}
    for number, part in enumerate(parts, 1):
        name = f'model-0000{number}-of-00002.safetensors'
        save_file(part, str(init / name))
        mapping.update({k: name for k in part})
    (init / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': mapping}))
    (init / 'config.json').write_text('{}')
    save_student(model, str(init), str(out))
    index, shards = checkpoint_files(out)
    assert index == out / 'model.safetensors.index.json'
    assert shards == [out / 'model.safetensors']
    # Existing monolithic provenance and rdiff_proj's old local workaround use
    # the weight file digest. A redundant valid index must not change identity.
    assert checkpoint_hash(out) == hashlib.sha256(shards[0].read_bytes()).hexdigest()


@pytest.mark.parametrize('kind', ['wrong_keys', 'other_shard', 'extra_shard'])
def test_indexed_single_file_still_rejects_inconsistent_layouts(tmp_path, kind):
    save_file({'weight': torch.ones(2, 2)}, str(tmp_path / 'model.safetensors'))
    mapping = {'weight': 'model.safetensors'}
    if kind == 'wrong_keys':
        mapping = {'not_a_stored_tensor': 'model.safetensors'}
    elif kind == 'other_shard':
        mapping = {'weight': 'other.safetensors'}
        save_file({'weight': torch.zeros(2, 2)}, str(tmp_path / 'other.safetensors'))
    else:
        save_file({'extra': torch.zeros(2, 2)}, str(tmp_path / 'extra.safetensors'))
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': mapping}))
    with pytest.raises(AssertionError):
        checkpoint_files(tmp_path)


@pytest.mark.parametrize('composite', [False, True])
def test_qwen35_readout_gain_matches_actual_norm(tmp_path, composite):
    Qwen3_5RMSNorm = pytest.importorskip('transformers.models.qwen3_5.modeling_qwen3_5').Qwen3_5RMSNorm
    norm = Qwen3_5RMSNorm(2)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([0.5, -0.2]))
    W = torch.tensor([[1., 2.], [-3., 4.], [2., -1.]])
    save_file({'model.embed_tokens.weight': W,
               'model.norm.weight': norm.weight.detach()}, str(tmp_path / 'model.safetensors'))
    text = {'model_type': 'qwen3_5_text'}
    config = {'model_type': 'qwen3_5', 'text_config': text} if composite else text
    (tmp_path / 'config.json').write_text(json.dumps(config))
    Wgot, gain, _, _ = weights(str(tmp_path))
    v = torch.tensor([1., 0.])
    x = torch.tensor([0., 1.])  # x dot v = 0 removes the radial derivative term
    _, actual = torch.autograd.functional.jvp(lambda z: W @ norm(z), x, v)
    rms = torch.sqrt(x.square().mean() + norm.eps)
    torch.testing.assert_close(scores(Wgot, gain, v.numpy()), (actual * rms).double())


def test_ordinary_rmsnorm_gain_remains_weight(tmp_path):
    W, gain = torch.ones(3, 2), torch.tensor([2., 3.])
    save_file({'model.embed_tokens.weight': W, 'model.norm.weight': gain}, str(tmp_path / 'model.safetensors'))
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'qwen2'}))
    assert torch.equal(weights(str(tmp_path))[1], gain)


@pytest.mark.parametrize('module_name', ['rdiff_read', 'diff_compare', 'rot_read'])
def test_spearman_ties_have_zero_correlation_for_independent_binary_columns(module_name):
    module = importlib.import_module(module_name)
    a, b = np.array([0., 0., 1., 1.]), np.array([0., 1., 0., 1.])
    # These balanced binary columns are independent. Average tied ranks are
    # affine transforms of them, so Spearman's rho must be zero, in any order.
    for permutation in (np.arange(4), np.array([3, 0, 2, 1])):
        aa, bb = a[permutation], b[permutation]
        if module_name == 'rot_read':
            aa, bb = torch.from_numpy(aa), torch.from_numpy(bb)
        ra, rb = np.asarray(module.rank(aa)), np.asarray(module.rank(bb))
        assert abs(float(np.corrcoef(ra, rb)[0, 1])) < 1e-12
    # exact average ranks on three levels with unequal ties (a rank that is affine in x, or min/max/dense ties, fails)
    x = np.array([10., 100., 10., 20., 10.])
    r = np.asarray(module.rank(torch.from_numpy(x) if module_name == 'rot_read' else x), dtype=float)
    np.testing.assert_allclose(r - r.min(), [0., 3., 0., 2., 0.])


def tokenizers(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    a, b = Tokenizer(WordLevel({'unk': 0, 'word': 1}, unk_token='unk')), Tokenizer(WordLevel({'unk': 0, 'word': 1}, unk_token='unk'))
    a.add_tokens(['token_a', 'token_b'])
    b.add_tokens(['token_b', 'token_a'])
    paths = [tmp_path / name for name in ('a', 'b')]
    for path, tokenizer in zip(paths, (a, b)):
        path.mkdir()
        tokenizer.save(str(path / 'tokenizer.json'))
    return a, b, paths


def test_added_token_id_mismatch_is_rejected(tmp_path):
    a, b, paths = tokenizers(tmp_path)
    assert a.get_vocab() != b.get_vocab()
    assert a.token_to_id('token_a') == b.token_to_id('token_b')
    with pytest.raises(AssertionError, match='tokenizers differ'):
        same_tokenizer(*paths, 4, 4)


def test_equal_added_token_mapping_survives_reserialization(tmp_path):
    _, _, paths = tokenizers(tmp_path)
    data = json.loads((paths[0] / 'tokenizer.json').read_text())
    data['added_tokens'].reverse()
    (paths[1] / 'tokenizer.json').write_text(json.dumps(data, indent=4, sort_keys=True))
    same_tokenizer(*paths, 4, 4)


def test_diffrec_records_declare_raw_state_coordinates():
    from test_diffrec import DiffrecTest
    fixture = DiffrecTest('test_record_writer_contract_and_calibration')
    fixture.setUp()
    try:
        out, _, report = fixture.run_record('0.125+1')
        with np.load(out / 'rdiff.npz') as data:
            assert len(fixture.model.model.layers) - 1 in data['layers']
        assert report['args'].get('raw_states') is True
    finally:
        fixture.doCleanups()
