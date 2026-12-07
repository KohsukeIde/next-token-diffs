"""CPU regressions for duplicate paraphrases and the on9b catalogue shards.

No model imports or scientific commands run. NTDIFF_AUDIT_REPO optionally selects
another checkout; otherwise this file belongs in the repository's tests directory.
"""
import argparse
import ast
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import sys

import pytest

ROOT = Path(os.environ.get('NTDIFF_AUDIT_REPO', Path(__file__).resolve().parents[1]))


def load(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def edge(monkeypatch):
    # Use the actual archival first-answer grader without changing global imports
    # beyond this test; the auxiliary reader imports these unqualified names.
    grader = load('experiments/facts/regrade_gen.py', 'ver24_regrade')
    monkeypatch.setitem(sys.modules, 'regrade_gen', grader)
    rule = load('experiments/facts/rule_eval.py', 'ver24_rule')
    monkeypatch.setitem(sys.modules, 'rule_eval', rule)
    return load('experiments/fact_analysis/analysis_edge_forced.py', 'ver24_edge')


def fixture_rows():
    facts = [dict(region=0, true='French', rule_A='German', rewrite='Person speaks',
                  paraphrase=['Language of person', 'Language of person'])]
    rows = [dict(fact=0, kind=kind, prompt=prompt, true='French', completion=completion)
            for kind, prompt, completion in [
                ('rw', 'Person speaks', 'French.'),
                ('pp', 'Language of person', 'German.'),
                ('pp', 'Language of person', 'French.')]]
    return facts, rows


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


def test_repeated_paraphrases_preserve_every_forced_join_key(edge, tmp_path):
    facts, rows = fixture_rows()
    actual = edge.greedy(write_rows(tmp_path / 'rows.jsonl', rows), facts, ['German'])
    # the two occurrences of one paraphrase are graded differently: the first occurrence keeps index 0
    expected = {(0, 'rw', 0): False, (0, 'pp', 0): True, (0, 'pp', 1): False}
    forced = edge.margins({'new_A_per_fact': [{'rw': -1., 'pp_all': [1., -1.]}]})
    assert actual == expected
    assert set(actual) == set(forced)
    assert edge.rate(actual, forced) == (pytest.approx(1 / 3), 3)


def test_surplus_repeated_paraphrase_is_rejected(edge, tmp_path):
    facts, rows = fixture_rows()
    rows.append(dict(rows[-1]))
    with pytest.raises(ValueError, match='Unexpected paraphrase occurrence'):
        edge.greedy(write_rows(tmp_path / 'rows.jsonl', rows), facts, ['German'])


def test_unique_paraphrases_keep_their_original_indices_and_scores(edge, tmp_path):
    facts, rows = fixture_rows()
    facts[0]['paraphrase'][1] = 'Person native language'
    rows[2].update(prompt='Person native language', completion='French.')
    # Row order must not determine the index for distinct prompt strings.
    actual = edge.greedy(write_rows(tmp_path / 'rows.jsonl', list(reversed(rows))), facts, ['German'])
    assert actual == {(0, 'rw', 0): False, (0, 'pp', 0): True, (0, 'pp', 1): False}
    assert edge.rate(actual, actual) == (pytest.approx(1 / 3), 3)


def online_parser():
    """Execute only the real parser setup, with its actual imported choice keys.

    Reading the AST avoids importing torch/models or calling the GPU entrypoint.
    The parser's SAMPLES/PROMPTS choices come from eval_math, not a copied list.
    """
    shared = ast.parse((ROOT / 'experiments/_shared/eval_math.py').read_text())
    choices = {}
    for node in shared.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {'SAMPLES', 'PROMPTS'}:
                    choices[target.id] = {ast.literal_eval(key): None for key in node.value.keys}
    assert set(choices) == {'SAMPLES', 'PROMPTS'}
    path = ROOT / 'experiments/baselines/online_math.py'
    tree = ast.parse(path.read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    setup = []
    for node in main.body:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'parse_args'):
            break
        setup.append(node)
    else:
        pytest.fail('online_math.main has no parse_args boundary')
    namespace = dict(choices, argparse=argparse, __doc__=ast.get_docstring(tree))
    exec(compile(ast.Module(body=setup, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['p']


def test_on9b_catalogue_parses_and_covers_all_192_shards_once():
    text = (ROOT / 'experiments/commands/baselines.md').read_text()
    blocks = [block for block in re.findall(r'```bash\n(.*?)```', text, re.S)
              if '/runs/online/on9b/' in block]
    assert len(blocks) == 24
    parser, calls = online_parser(), []
    for block in blocks:
        match = re.search(r'for shard in ([0-9 ]+); do', block)
        assert match, 'expected an explicit eight-shard loop'
        shards = list(map(int, match.group(1).split()))
        assert len(shards) == 8
        lines = [line.strip() for line in block.splitlines() if line.strip().startswith('python ')]
        assert len(lines) == 1
        for shard in shards:
            line = lines[0].replace('${shard}', str(shard))
            line = line.replace('$NTDIFF_ROOT', '/audit-unused').replace('$EXPERIMENTS', str(ROOT / 'experiments'))
            argv = shlex.split(line)
            assert Path(argv[1]) == ROOT / 'experiments/baselines/online_math.py'
            args = parser.parse_args(argv[2:])
            assert args.set == 'math500'
            assert args.out == f'/audit-unused/runs/online/on9b/s{shard}of192'
            assert args.shard == f'{shard}/192'
            calls.append(args)
    assert len(calls) == 192
    assert Counter(args.shard for args in calls) == Counter({f'{i}/192': 1 for i in range(192)})
    assert len({args.out for args in calls}) == 192
