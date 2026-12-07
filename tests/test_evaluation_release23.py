"""CPU audit regressions. GPU/model/vLLM calls are explicit stubs, not generation tests.

The style tokenizer and chat-template rendering are real Transformers/tokenizers CPU calls.
The vLLM stub models the pinned v0.32.0 default add_special_tokens=True documented by vLLM.
"""
import pytest
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]


def module(root, rel, name):
    spec = importlib.util.spec_from_file_location(name, root / rel)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def tokenizer(auto_bos=True):
    # Minimal template preserving the two independent BOS behaviors of the primary
    # R1-Distill-Llama config. The audit separately ran its exact upstream template.
    # Upstream: deepseek-ai/DeepSeek-R1-Distill-Llama-8B, revision
    # 6a6f4aa4197940add57724a7707d069478df56b1 (tokenizer_config.json).
    config = {'bos_token': '<bos>', 'chat_template':
              "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}"}
    bos = config['bos_token']
    if isinstance(bos, dict):
        bos = bos['content']
    backend = Tokenizer(models.WordLevel({'[UNK]': 0, bos: 1, 'x': 2, 'Hello': 3}, unk_token='[UNK]'))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    if auto_bos:
        backend.post_processor = processors.TemplateProcessing(single=f'{bos} $A', special_tokens=[(bos, 1)])
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', bos_token=bos,
                                  chat_template=config['chat_template'])


def style_case(root, directory, policy=None, auto_bos=True, template='chat'):
    mod = module(root, 'experiments/style/eval_style.py', 'audit_style')
    directory.mkdir(parents=True)
    (directory / 'data').mkdir()
    (directory / 'data/chat_held.jsonl').write_text(json.dumps({'id': 'p0', 'prompt': 'Hello'}) + '\n')
    mod.R = str(directory)
    tok = tokenizer(auto_bos)
    captured = []
    class LLM:
        def __init__(self, **kwargs):
            pass
        def generate(self, prompts, sampling):
            captured.extend(tok(p, add_special_tokens=True)['input_ids'] for p in prompts)
            return [NS(outputs=[NS(text='thee thou', finish_reason='stop')]) for p in prompts]
    fake = ModuleType('vllm')
    fake.LLM, fake.SamplingParams = LLM, lambda **kwargs: NS(**kwargs)
    argv = ['--ckpt', 'unused', '--name', 'case', '--out', 'result', '--template', template]
    if policy:
        argv += ['--bos-policy', policy]
    with patch.dict(sys.modules, {'vllm': fake}), patch('torch.cuda.is_available', return_value=True), \
            patch('transformers.AutoTokenizer.from_pretrained', return_value=tok), contextlib.redirect_stdout(io.StringIO()):
        mod.main(argv)
    summary = json.loads((directory / 'result/case.json').read_text())
    return {'leading_bos_count': len(captured[0]) - len(list(__import__('itertools').dropwhile(lambda x: x == 1, captured[0]))),
            'prompt_ids': captured[0], 'summary': summary}


def stub_module(name, **values):
    mod = ModuleType(name)
    mod.__dict__.update(values)
    return mod


def output_case(root, directory, kind):
    directory.mkdir(parents=True)
    (directory / 'data').mkdir()
    facts = [{'case_id': 1, 'subject': 'Example', 'true': 'old', 'new_A': 'new A', 'new_B': 'new B'}]
    (directory / 'data/facts.json').write_text(json.dumps(facts))
    metrics = {'rw_success': 1., 'pp_success': 1., 'nb_specificity': 1.}
    per = [{'rw': [1.], 'pp': [1.], 'nb': [1.]}]
    def model(*args, **kwargs):
        w = torch.nn.Parameter(torch.ones(2, 2))
        return NS(model=NS(layers=[NS(mlp=NS(down_proj=NS(weight=w)))]),
                  named_parameters=lambda: [('model.layers.0.mlp.down_proj.weight', w)])
    common = stub_module('common', R=str(directory), kl_stats=lambda *a, **k: {'kl/base||edit': 0., 'kl/base||m': 0.},
                         load_hf=model, load_seqs=lambda *a, **k: [([2, 3], 1, 'p0')])
    fs = stub_module('facts', LAYERS=(0,), at_subject=lambda *a: None,
                     fact_metrics=lambda *a, **k: (metrics, per), memit=lambda *a, **k: [],
                     select_facts=lambda *a, **k: (facts, {'n': 1}),
                     target_z=lambda *a, **k: (torch.ones(2), {'nll': 0., 'delta_rel': 0.}),
                     wiki_cov=lambda *a, **k: ({}, 1))
    output = directory / 'fresh/nested'
    if kind == 'eval_facts':
        argv = ['eval_facts', '--ckpts', 'base=models/base', '--out', str(output / 'evals.json')]
        target = output / 'evals.json'
    else:
        argv = ['build_memit', '--n', '1', '--lams', '1', '--out', str(output)]
        target = output / 'report.json'
    with patch.dict(sys.modules, {'common': common, 'facts': fs, 'st_numpy': stub_module('st_numpy')}), \
            patch('torch.cuda.is_available', return_value=True), patch('transformers.AutoTokenizer.from_pretrained', return_value=NS()), \
            patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
        mod = module(root, f'experiments/facts/{kind}.py', 'audit_output')
        if kind == 'build_memit':
            mod.save_patch = lambda *args, **kwargs: None
        try:
            mod.main()
        except FileNotFoundError as exc:
            return {'status': 'FileNotFoundError', 'filename': exc.filename}
    assert target.is_file()
    return {'status': 'written', 'keys': list(json.loads(target.read_text()))}


def analysis_output_case(root, directory, filename):
    directory.mkdir(parents=True)
    # Keep this fixture focused on file output; the scientific input joins are not simulated.
    fake = stub_module('analysis_edge_forced', designs=lambda: {}, margins=lambda x: x, greedy=lambda *a: {})
    from ntdiff.eval.facts import first_answer
    rule_helper = stub_module('rule_eval', first_answer=first_answer)
    with patch.dict(sys.modules, {'analysis_edge_forced': fake, 'rule_eval': rule_helper}), contextlib.redirect_stdout(io.StringIO()):
        mod = module(root, f'experiments/fact_analysis/{filename}.py', 'audit_analysis_output')
        if filename == 'analysis_edge_conf':
            argv = [filename, '--root', str(directory), '--out', str(directory / 'fresh/result.json')]
        elif filename == 'analysis_edge_forced':
            mod.designs = lambda: {}
            argv = [filename, '--root', str(directory), '--out', str(directory / 'fresh/result.json')]
        else:
            argv = [filename, '--py', str(directory), '--out', str(directory / 'fresh/result.json')]
        with patch.object(sys, 'argv', argv):
            try:
                mod.main()
            except FileNotFoundError as exc:
                return {'status': 'FileNotFoundError', 'filename': exc.filename}
    assert (directory / 'fresh/result.json').is_file()
    return {'status': 'written'}



@pytest.mark.parametrize('policy,auto_bos,template,expected', [
    (None, True, 'chat', 1), ('published', True, 'chat', 2),
    (None, False, 'chat', 1), (None, True, 'qa', 1),
])
def test_style_bos_protocol(tmp_path, policy, auto_bos, template, expected):
    value = style_case(ROOT, tmp_path / 'style', policy, auto_bos, template)
    assert value['leading_bos_count'] == expected
    assert value['summary']['bos_policy'] == (policy or 'single')
    assert value['summary']['bos_stripped'] == (policy != 'published' and auto_bos and template == 'chat')
    assert value['summary']['styled'] == 1.


@pytest.mark.parametrize('name', ['eval_facts', 'build_memit'])
def test_facts_create_output_directory(tmp_path, name):
    assert output_case(ROOT, tmp_path / name, name)['status'] == 'written'


@pytest.mark.parametrize('name', ['analysis_edge_conf', 'analysis_edge_forced', 'analysis_reach_ratio'])
def test_fact_analysis_creates_output_parent(tmp_path, name):
    assert analysis_output_case(ROOT, tmp_path / name, name)['status'] == 'written'
