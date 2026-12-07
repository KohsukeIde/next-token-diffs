"""CPU checks for restored style utilities; no model or dataset download."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]
STYLE = ROOT / 'experiments/style'


def test_style_readme_is_shipped():
    assert (STYLE / 'README.md').is_file()   # the root README links to it


def load(name):
    spec = importlib.util.spec_from_file_location('style_' + name, STYLE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize('name', ['eval_style', 'make_sft_from_gen'])
def test_style_import_and_help(name, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['pytest', '--not-a-style-option'])
    load(name)  # importing must neither parse sys.argv nor open model/data files
    env = dict(os.environ, NTDIFF_ROOT=str(tmp_path), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    p = subprocess.run([sys.executable, str(STYLE / (name + '.py')), '--help'], cwd=tmp_path,
                       env=env, text=True, capture_output=True)
    assert p.returncode == 0, p.stderr
    assert 'usage:' in p.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('text,expected', [
    ('', {'distinct': 0, 'markers': 0, 'words': 1}),
    ('thou thou thee', {'distinct': 2, 'markers': 3, 'words': 3}),
    ("thee's thoust", {'distinct': 0, 'markers': 0, 'words': 2}),
    ("The THEE, O'ER!", {'distinct': 2, 'markers': 2, 'words': 3}),
])
def test_style_marker_readout(text, expected):
    assert load('eval_style').score(text) == expected


def test_style_sft_removes_system_preserves_completion(tmp_path, monkeypatch):
    monkeypatch.setenv('NTDIFF_ROOT', str(tmp_path))
    prompts = [{'id': 'a', 'prompt': 'Question A', 'system': 'Style please'},
               {'id': 'b', 'prompt': 'Question B', 'system': 'Style please'}]
    samples = [{'id': 'a', 'j': 1, 'prompt_ids': [99], 'completion_ids': [5, 7], 'finish': 'stop'},
               {'id': 'b', 'prompt_ids': [98], 'completion_ids': [8, 9], 'finish': 'length'}]
    (tmp_path / 'prompts.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in prompts))
    (tmp_path / 'samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in samples))
    seen = []
    class Tokenizer:
        @classmethod
        def from_pretrained(cls, path):
            seen.append(path)
            return cls()
        def apply_chat_template(self, messages, **kwargs):
            assert messages == [{'role': 'user', 'content': 'Question A'}]
            assert kwargs == {'tokenize': False, 'add_generation_prompt': True, 'enable_thinking': False}
            return 'user-only prompt'
        def __call__(self, text, **kwargs):
            assert text == 'user-only prompt' and kwargs == {'add_special_tokens': False}
            return {'input_ids': [1, 2, 3]}
    monkeypatch.setitem(sys.modules, 'transformers', types.SimpleNamespace(AutoTokenizer=Tokenizer))
    mod = load('make_sft_from_gen')
    tokenizer_path = str(tmp_path / 'models/base')
    mod.main(['--gen', 'samples.jsonl', '--prompts', 'prompts.jsonl', '--tok', tokenizer_path, '--out', 'result'])
    out = [json.loads(s) for s in (tmp_path / 'result/gen.jsonl').read_text().splitlines()]
    assert out == [{'id': 'a', 'j': 1, 'prompt_ids': [1, 2, 3], 'completion_ids': [5, 7], 'finish': 'stop'}]
    assert seen == [tokenizer_path]
    assert json.loads((tmp_path / 'result/summary.json').read_text()) == {'rows_in': 2, 'rows': 1}


def test_source_sft_help(tmp_path):
    experiments = ROOT / 'experiments'
    paths = [str(experiments / p) for p in ('_shared', '_shared/vendor', 'baselines')]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), NTDIFF_ROOT=str(tmp_path),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    p = subprocess.run([sys.executable, str(experiments / 'baselines/distill.py'), '--help'],
                       cwd=tmp_path, env=env, text=True, capture_output=True, timeout=30)
    assert p.returncode == 0, p.stderr
    assert '--train-params' in p.stdout
    assert '+40% positions' in ' '.join(p.stdout.split())
