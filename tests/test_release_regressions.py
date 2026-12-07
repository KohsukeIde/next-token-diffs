"""Regression tests for defects reproduced in the 2026-12-08 review."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_single_gpu_export_of_sharded_input(tmp_path):
    from ntdiff.common import save_student
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.proj = torch.nn.Linear(2, 3, bias=False)
    model.lm_head = torch.nn.Linear(3, 4, bias=False)
    model.config = SimpleNamespace(tie_word_embeddings=False)
    source = {k: v.detach().clone() for k, v in model.state_dict().items()}
    init = tmp_path / 'init'; init.mkdir()
    weights = {}
    for i, (k, v) in enumerate(source.items()):
        shard = f'shard{i}.safetensors'
        save_file({k: v}, str(init / shard))
        weights[k] = shard
    (init / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weights}))
    out = tmp_path / 'out'
    save_student(model, str(init), str(out))
    with safe_open(str(out / 'model.safetensors'), framework='pt') as f:
        assert set(f.keys()) == set(source)
        for k, v in source.items():
            assert f.get_tensor(k).dtype == v.dtype
            torch.testing.assert_close(f.get_tensor(k), v, atol=0, rtol=0)
    index = json.loads((out / 'model.safetensors.index.json').read_text())
    assert set(index['weight_map']) == set(source)
    assert all((out / name).exists() for name in index['weight_map'].values())


def test_merge_rejects_mixed_sampler_and_keeps_metadata(tmp_path):
    merge = load('review_merge', 'experiments/_shared/merge_eval.py')
    paths = []
    for i in range(2):
        p = tmp_path / f's{i}of2'; p.mkdir()
        row = dict(shard=f'{i}/2', set='math500', ckpt='m', max_tokens=100,
                   samples=1, total=1, n_problems=1, ok=i, cut=0, tokens_sum=10,
                   verbatim_loop_end=0, repetitive_end=0, think_closed=1,
                   presence_penalty=float(i) * 1.5, temperature=.6)
        p = p / 'scores.json'; p.write_text(json.dumps(row)); paths.append(p)
    with pytest.raises(AssertionError, match='presence_penalty'):
        merge.merge(str(tmp_path))
    row['presence_penalty'] = 0.; paths[-1].write_text(json.dumps(row))
    result = merge.merge(str(tmp_path))
    assert result['acc'] == .5
    assert result['presence_penalty'] == 0. and result['temperature'] == .6


# The grader limits the child's address space with RLIMIT_AS, which macOS does not let a process set; these two tests run on Linux.
LINUX = pytest.mark.skipif(sys.platform != 'linux', reason='the coding grader sets RLIMIT_AS (Linux)')


@LINUX
@pytest.mark.parametrize('ending', ['', '\nraise SystemExit(0)', '\nimport os; os._exit(0)'])
def test_wrong_code_does_not_pass_by_exiting(ending, tmp_path, monkeypatch):
    monkeypatch.setenv('TMPDIR', str(tmp_path))
    code = load('review_eval_code', 'experiments/rotation/eval_code.py')
    row = dict(test='def check(candidate):\n    assert candidate() == 42', entry_point='answer')
    res = code.execute_sample(('def answer(): return 0' + ending, row, 'humanevalplus'))
    assert res['ok'] == 0 and res['exit_ok'] == (1 if ending else 0)   # exit_ok keeps the old verdict (exit status alone)
    assert code.execute_sample(('def answer(): return 42', row, 'humanevalplus'))['ok'] == 1


@LINUX
def test_code_runner_preserves_direct_script_argv(tmp_path, monkeypatch):
    monkeypatch.setenv('TMPDIR', str(tmp_path))
    code = load('review_eval_code', 'experiments/rotation/eval_code.py')
    assert code.execute_program('import sys\nassert len(sys.argv) == 1\nassert sys.argv[0].endswith("solution.py")', 5)['ok'] == 1
