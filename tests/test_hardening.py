from __future__ import annotations

import ast
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(relative):
    spec = importlib.util.spec_from_file_location(Path(relative).stem, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_endpoint_tail():
    from ntdiff.train.target import log_target
    ids = torch.tensor([[0]])
    d, te, al = torch.tensor([[np.log(.2)]]), torch.tensor([np.log(.8)]), torch.ones(1)
    z = torch.tensor([[30., 0., 0.]], dtype=torch.float64)
    exact = log_target(z, ids, d, al, te, 'endpoint').exp()
    torch.testing.assert_close(exact, torch.tensor([[.2, .4, .4]], dtype=torch.float64), atol=1e-6, rtol=0)
    assert log_target(z, ids, d, al, te, 'endpoint', 'clamp').exp()[0, 0] > .99
    z = torch.tensor([[1., 0., 0.]], dtype=torch.float64)
    torch.testing.assert_close(log_target(z, ids, d, al, te, 'endpoint'),
                               log_target(z, ids, d, al, te, 'endpoint', 'clamp'), atol=1e-6, rtol=0)
    from ntdiff.controls.recipient_kl import outside_logmass
    lp = z.log_softmax(-1)
    torch.testing.assert_close(outside_logmass(lp, torch.tensor([[0, 0, -1]])),
                               torch.logsumexp(lp[:, 1:], 1))


def test_stay_rows_serialized(tmp_path):
    from ntdiff.file.subset import stay_rows
    arrays = dict(ids=np.array([[0, 1]] * 3), offset=np.array([0, 3]),
                  lp_b=np.array([[-.3, -1.6]] * 3, np.float16),
                  lp_e=np.array([[-.7, -1.2]] * 3, np.float16),
                  ctail=np.array([.1234] * 3, np.float16),
                  tail_b=np.array([-2.] * 3, np.float32), tail_e=np.array([-1.] * 3, np.float32))
    np.savez(tmp_path / 'source.npz', **arrays)
    with np.load(tmp_path / 'source.npz') as z:
        result = stay_rows(dict(z), np.array([1]))
    np.savez(tmp_path / 'labels.npz', **result)
    with np.load(tmp_path / 'labels.npz') as z:
        assert np.all((z['lp_e'] - z['lp_b'] - z['ctail'][:, None])[[0, 2]] == 0.)
        assert z['lp_e'].dtype == arrays['lp_b'].dtype
        np.testing.assert_array_equal(z['tail_e'][[0, 2]], z['tail_b'][[0, 2]])
        for key in arrays:
            if key == 'offset':
                assert z[key].tobytes() == arrays[key].tobytes()
            else:
                assert z[key][1].tobytes() == arrays[key][1].tobytes()


@pytest.mark.parametrize('path', ['ntdiff/eval/_mathqa.py', 'experiments/_shared/vendor/mathqa.py'])
def test_loop_signals(path):
    loop = load(path).loop_signals
    assert loop(('a b c d ' * 10) + 'x')['verbatim_loop_end']
    assert not loop(' '.join('word%d' % i for i in range(39)))['verbatim_loop_end']
    assert loop('a b c d e f g ' * 300)['verbatim_loop_end']


@pytest.mark.parametrize('path', ['ntdiff/eval/_regrade.py', 'experiments/facts/regrade_gen.py'])
def test_sentence_end(path):
    first = load(path).first_sentence
    assert first('ITALIAN. German.') == 'ITALIAN. German.'
    assert first('ITALIAN. German.', strict=True) == 'ITALIAN.'
    for strict in (False, True):
        assert first('J. S. Bach was German. He lived.', strict) == 'J. S. Bach was German.'
    assert first('U.S. citizen. Next.', True) == 'U.S. citizen.'
    assert first('ITALIAN! German.', True) == 'ITALIAN!'
    assert first('ITALIAN? German.', True) == 'ITALIAN?'


@pytest.mark.parametrize('script', ['ntdiff.eval.facts', 'experiments/facts/rule_eval.py'])
def test_rule_output(tmp_path, script):
    (tmp_path / 'data').mkdir()
    (tmp_path / 'runs/py/build_rule').mkdir(parents=True)
    (tmp_path / 'gen').mkdir()
    facts = [dict(region=i, true='German', rule_A='Italian') for i in (0, 1)]
    (tmp_path / 'data/facts_ruleH.json').write_text(json.dumps(facts))
    (tmp_path / 'runs/py/build_rule/report.json').write_text(json.dumps({'objects': ['Italian']}))
    records = [dict(fact=0, completion='German and ITALIAN.'), dict(fact=0, completion='German.'),
               dict(fact=1, completion='Italianish.'), dict(fact=1, completion='Italian.'),
               dict(fact=1, completion='German, Italian.')]
    (tmp_path / 'gen/test_rule_A.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    cmd = [sys.executable] + (['-m', script] if script.startswith('ntdiff.') else [str(ROOT / script)])
    subprocess.run(cmd + ['--dirs', 'gen', '--out', str(tmp_path / 'out')], check=True,
                   env=dict(os.environ, NTDIFF_ROOT=str(tmp_path), PYTHONPATH=str(ROOT)), capture_output=True)
    out = json.loads((tmp_path / 'out/rule_eval.json').read_text())['test_rule_A']['rule_A']
    assert out['groups'] == 2 and out['answers_per_fact'] == {'min': 2, 'max': 3}
    assert out['any_new_mention'] == pytest.approx((.5 + 2 / 3) / 2)
    assert out['pooled']['any_new_mention'] == .6
    assert out['any_new'] == pytest.approx(1 / 6)


def test_merge_shards(tmp_path):
    merge = load('experiments/_shared/merge_eval.py').merge
    parts = []
    for i in range(2):
        part = dict(shard=f'{i}/2', set='math500', ckpt='model', max_tokens=100, samples=1,
                    n_problems=2, total=2, ok=i, cut=0, tokens_sum=12,
                    verbatim_loop_end=0, repetitive_end=0, think_closed=2)
        path = tmp_path / f's{i}of2/scores.json'
        path.parent.mkdir()
        path.write_text(json.dumps(part))
        parts.append((path, part))
    assert merge(tmp_path)['acc'] == .25
    path, part = parts[1]
    for key, bad in [('shard', '2/2'), ('shard', '1/3'), ('set', 'gsm8k'), ('ckpt', 'other'),
                     ('max_tokens', 101), ('samples', 2)]:
        path.write_text(json.dumps(dict(part, **{key: bad})))
        with pytest.raises(AssertionError, match=key):
            merge(tmp_path)
    path.write_text(json.dumps(part))


def test_mean_kl_logspace():
    from ntdiff.controls.recipient_kl import mean_kl
    rng = np.random.default_rng(9)
    ids = np.tile([0, 1, -1], (10, 1))
    p = rng.dirichlet(np.ones(4), 10)
    lpu, lpo = np.log(p[:, :3]), np.log(p[:, 2:].sum(1))
    d = rng.uniform(-20, 20, (10, 3))
    for alpha in (0., .25, 1., 2.):
        pu = np.where(ids >= 0, np.exp(lpu), 0.)
        e = np.where(ids >= 0, np.exp(alpha * d), 0.)
        zz = np.exp(lpo) + (pu * e).sum(1)
        old = ((pu * e * alpha * d).sum(1) / zz - np.log(zz)).mean()
        assert mean_kl(lpu, lpo, ids, d, alpha) == pytest.approx(old, abs=1e-9)
    assert np.isfinite(mean_kl(lpu, lpo, ids, np.full_like(d, 2000.), 1.))


def test_manifest_optional_imports(tmp_path, monkeypatch):
    mod = load('experiments/_shared/run_manifest.py')
    monkeypatch.setitem(sys.modules, '_clock', None)
    monkeypatch.setitem(sys.modules, 'result_audit', None)
    assert mod._stamp(tmp_path)['time_source'].startswith('file system')
    with pytest.raises(SystemExit, match='check: needs result_audit, which is not part of the public release'):
        mod.check_result_for_decision({}, {})
    args = mod.parser().parse_args(['start', '--out', str(tmp_path), '--cmd', 'test', '--repo', str(ROOT)])
    # Avoid running pip or scanning the repository; retain actual manifest writes.
    monkeypatch.setattr(mod, '_git', lambda *a: {'commit': 'abc', 'dirty': False})
    monkeypatch.setattr(mod, '_python', lambda *a: {})
    mod.start(args)
    mod.finish(mod.parser().parse_args(['finish', '--out', str(tmp_path), '--status', '0']))
    assert json.loads((tmp_path / mod.MANIFEST).read_text())['exit_status'] == 0


def test_bias_head_config():
    mod = load('experiments/rotation/bias_head.py')
    for cfg in ({'tie_word_embeddings': True}, {'text_config': {'tie_word_embeddings': True}},
                {'tie_word_embeddings': True, 'text_config': {'tie_word_embeddings': True}}):
        mod.untie_config(cfg)
        assert cfg['tie_word_embeddings'] is False
        assert cfg.get('text_config', {}).get('tie_word_embeddings', False) is False
    with pytest.raises(SystemExit, match='--alpha must be nonzero'):
        mod.run(SimpleNamespace(alpha=0))


def test_checkpoint_hash(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'experiments/rotation'))
    mod = load('experiments/rotation/rot_xcommon.py')
    single = tmp_path / 'model.safetensors'
    single.write_bytes(b'single checkpoint')
    assert mod.checkpoint_hash(tmp_path) == hashlib.sha256(single.read_bytes()).hexdigest()
    single.unlink()
    shard = tmp_path / 'model-00001-of-00001.safetensors'
    shard.write_bytes(b'shard checkpoint')
    index = tmp_path / 'model.safetensors.index.json'
    index.write_text(json.dumps({'weight_map': {'weight': shard.name}}))
    assert mod.checkpoint_hash(tmp_path) == hashlib.sha256(index.read_bytes() + shard.read_bytes()).hexdigest()


def test_save_all_samples(tmp_path):
    from ntdiff.eval.math import save_samples
    rows = [{'id': 'p0'}, {'id': 'p1'}]
    outs = [SimpleNamespace(outputs=[SimpleNamespace(text=t) for t in texts])
            for texts in [('first', 'second'), ('third', 'fourth')]]
    path = tmp_path / 'samples.jsonl.gz'
    save_samples(path, rows, outs)
    with gzip.open(path, 'rt') as f:
        data = [json.loads(line) for line in f]
    assert data == [dict(id=f'p{i}', sample=j, text=outs[i].outputs[j].text)
                    for i in range(2) for j in range(2)]


def parsed(relative):
    return ast.parse((ROOT / relative).read_text())


def run_node(node, namespace):
    """Exercise a CPU-only block of a GPU entrypoint without loading a model."""
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<entrypoint block>', 'exec'), namespace)


def test_bytes_all(tmp_path):
    tree = parsed('ntdiff/file/write.py')
    meta = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'meta' for t in n.targets))
    exprs = {k.value: v for k, v in zip(meta.keys, meta.values)}
    arrays = dict(IDS=np.zeros((3, 2), np.int32), LE=np.zeros((3, 2), np.float16),
                  LB=np.zeros((3, 2), np.float16), off=np.array([0, 3], np.int64))
    for extra in ({}, {k: np.zeros(3, np.float32) for k in ('tail_e', 'tail_b', 'ctail')}):
        path = tmp_path / 'labels.npz'
        np.savez(path, **arrays, **extra)
        ns = dict(arrays, extra=extra)
        actual = eval(compile(ast.Expression(exprs['bytes_all']), '<meta>', 'eval'), ns)
        with np.load(path) as z:
            assert actual == sum(z[k].nbytes for k in z.files)
        legacy = eval(compile(ast.Expression(exprs['bytes']), '<meta>', 'eval'), ns)
        assert legacy == sum(arrays[k].nbytes for k in ('IDS', 'LE', 'LB'))


def test_zero_warmup():
    import math
    tree = parsed('ntdiff/train/consume.py')
    sched = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'sched' for t in n.targets))
    fn = next(n for n in ast.walk(sched) if isinstance(n, ast.Lambda))
    for warmup in (0, 10):
        a = SimpleNamespace(warmup=warmup, steps=300)
        rate = eval(compile(ast.Expression(fn), '<schedule>', 'eval'), dict(a=a, math=math))
        for s in (0, 1, 9, 10, 299, 300):
            decay = .1 + .9 * .5 * (1 + math.cos(math.pi * min(1., s / max(1, a.steps))))
            old = min(1., (s + 1) / warmup) * decay if warmup else decay
            assert rate(s) == old


def test_missing_rule_gradient():
    tree = parsed('ntdiff/describe/bias.py')
    block = next(n for n in ast.walk(tree) if isinstance(n, ast.For)
                 and isinstance(n.target, ast.Name) and n.target.id == 'q'
                 and isinstance(n.iter, ast.Name) and n.iter.id == 'params')
    used, unmatched = torch.nn.Parameter(torch.tensor(2.)), torch.nn.Parameter(torch.tensor(3.))
    used.square().backward()
    run_node(block, dict(params=[used, unmatched], n=2))
    assert used.grad.item() == 2. and unmatched.grad is None


def test_append_mismatch_count():
    tree = parsed('ntdiff/file/convert.py')
    block = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                 and isinstance(n.test, ast.BoolOp)
                 and 'append_n' in ast.unparse(n.test))
    class Tokenizer:
        def decode(self, tokens, **kwargs):
            return ''.join(str(t) for t in tokens) + ('!' if len(tokens) > 1 else '')
    ns = dict(append_n=0, append_mismatches=0, append_bad=[], a=SimpleNamespace(append_check=100),
              mapped_pairs=[(1, list(range(30)))], rtok=Tokenizer(), r_ids=[1, 2])
    run_node(block, ns)
    assert ns['append_n'] == ns['append_mismatches'] == 30
    assert len(ns['append_bad']) == 20


def test_rotation_program_imports(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['pytest', '--collect-only'])
    for name in ('test_rot_vocab', 'test_rot_fit_pc', 'test_rdiff_read', 'test_diff_compare'):
        assert callable(load(f'experiments/rotation/{name}.py').main)
    assert list(tmp_path.iterdir()) == []


def test_packaging_links_and_notices():
    assert '"pyarrow"' in (ROOT / 'pyproject.toml').read_text()
    assert '      - pyarrow\n' in (ROOT / 'environment.yml').read_text()
    package = (ROOT / 'docs/package.md').read_text()
    for path in ('scripts/README.md', 'configs/README.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md'):
        assert f'(../{path})' in package
        assert (ROOT / 'docs' / '..' / path).is_file()
    notices = (ROOT / 'THIRD_PARTY_NOTICES.md').read_text()
    for name in ('mathqa.py', 'st_numpy.py'):
        assert f'experiments/_shared/vendor/{name}' in notices


def test_clamp_legacy_bitwise():
    from ntdiff.train.target import tilt
    torch.manual_seed(81)
    z = torch.randn(5, 12)
    ids = torch.tensor([[0, 3, -1]] * 5)
    d = torch.randn(5, 3)
    te, al = torch.randn(5), torch.ones(5)
    iu = ids.clamp_min(0).long()
    lz = z.log_softmax(-1)
    v = ids >= 0
    g = lz.gather(1, iu)
    pu = (g.exp() * v.float()).sum(1).clamp(max=1 - 1e-6)
    base = lz + (te - torch.log1p(-pu))[:, None]
    old = base.scatter_add(1, iu, torch.where(v, d - base.gather(1, iu), torch.zeros_like(d)))
    assert torch.equal(tilt(z, ids, d, al, te, 'endpoint', 'clamp'), old)


# ---- follow-ups to the review of this patch (2026-12-07)
def test_endpoint_tail_no_outside_mass():
    """A row whose unlisted tokens hold no finite mass gives a finite target, the source's probabilities on the list."""
    from ntdiff.train.target import log_target
    z = torch.tensor([[1., 0., -float('inf')]], dtype=torch.float64)
    ids = torch.tensor([[0, 1]])
    d = torch.log(torch.tensor([[.2, .8]], dtype=torch.float64))
    out = log_target(z, ids, d, torch.ones(1), torch.tensor([-20.], dtype=torch.float64), 'endpoint').exp()
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.tensor([[.2, .8, 0.]], dtype=torch.float64), atol=1e-6, rtol=0)


@pytest.mark.parametrize('path', ['ntdiff/eval/_regrade.py', 'experiments/facts/regrade_gen.py'])
def test_sentence_end_non_ascii_initial(path):
    first = load(path).first_sentence
    assert first('É. Zola was French. He lived.', strict=True) == 'É. Zola was French.'
    assert first('ÉCOLE. German.', strict=True) == 'ÉCOLE.'


def test_stay_rows_empty_selection():
    from ntdiff.file.subset import stay_rows
    arrays = dict(ids=np.array([[0, 1]] * 3), lp_b=np.array([[-.3, -1.6]] * 3, np.float16),
                  lp_e=np.array([[-.7, -1.2]] * 3, np.float16), ctail=np.array([.1234] * 3, np.float16))
    out = stay_rows(arrays, [])
    assert np.array_equal(out['lp_e'], arrays['lp_b']) and not out['ctail'].any()
    assert np.array_equal(arrays['lp_e'], np.array([[-.7, -1.2]] * 3, np.float16)), 'the input arrays are not changed'
