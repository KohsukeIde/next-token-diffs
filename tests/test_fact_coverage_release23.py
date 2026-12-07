"""CPU tests for opt-in fact coverage; the scientific grading rule stays unchanged."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ev():
    spec = importlib.util.spec_from_file_location('coverage_eval', ROOT / 'ntdiff/eval/facts.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fixture_rows():
    # The repeated paraphrase is legitimate source data, not a duplicate generation.
    facts = [dict(region=i, true='French', rule_A='German', rewrite=f'Person {i} speaks',
                  paraphrase=[f'Language of person {i}'] * (2 if i == 0 else 1)) for i in range(2)]
    rows = [dict(fact=i, kind=kind, prompt=prompt, true=h['true'],
                 new_A='', new_B='', completion='German.' if i == 0 else 'French.',
                 finish='eos', completion_ids=[1])
            for i, h in enumerate(facts)
            for kind, prompts in [('rw', [h['rewrite']]), ('pp', h['paraphrase'])]
            for prompt in prompts]
    return facts, rows


def run(ev, monkeypatch, directory, facts, rows, mode='published'):
    (directory / 'data').mkdir(parents=True)
    (directory / 'runs/py/build_rule').mkdir(parents=True)
    (directory / 'gen').mkdir()
    (directory / 'data/facts_ruleH.json').write_text(json.dumps(facts))
    (directory / 'runs/py/build_rule/report.json').write_text(json.dumps({'objects': ['German']}))
    (directory / 'gen/example_rule_A.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    monkeypatch.setattr(ev, 'R', str(directory))
    monkeypatch.setattr(sys, 'argv', ['facts', '--dirs', 'gen', '--out', str(directory / 'out'), '--coverage', mode])
    ev.rule_main()
    return json.loads((directory / 'out/rule_eval.json').read_text())


def diagnostics(directory):
    data = json.loads((directory / 'out/rule_coverage.json').read_text())
    return data, next(iter(data['files'].values()))


def test_complete_shuffled_multiset_keeps_metrics(ev, monkeypatch, tmp_path):
    facts, rows = fixture_rows()
    published = run(ev, monkeypatch, tmp_path / 'published', facts, rows)
    strict = run(ev, monkeypatch, tmp_path / 'strict', facts, list(reversed(rows)), 'strict')
    assert strict == published
    score = strict['example_rule_A']['rule_A']
    assert score['rule_consistent'] == .5 and score['pooled']['rule_consistent'] == .6
    whole, cov = diagnostics(tmp_path / 'strict')
    assert whole['complete'] and whole['mode'] == 'strict' and len(whole['facts_sha256']) == 64
    assert cov['complete'] and cov['expected_records'] == cov['records'] == 5
    assert cov['duplicate_prompts'] == cov['missing_prompts'] == []


def test_partial_published_scores_and_strict_refusal(ev, monkeypatch, tmp_path):
    facts, rows = fixture_rows()
    partial = [r for r in rows if r['fact'] == 0]
    result = run(ev, monkeypatch, tmp_path / 'published', facts, partial)
    assert result['example_rule_A']['rule_A']['rule_consistent'] == 1.
    _, cov = diagnostics(tmp_path / 'published')
    assert not cov['complete'] and cov['missing_facts'] == [1] and cov['missing_groups'] == ['1']
    assert cov['answers_per_fact'] == {'min': 0, 'max': 3}
    assert sum(x['count'] for x in cov['missing_prompts']) == 2
    with pytest.raises(ValueError, match='Strict coverage failed'):
        run(ev, monkeypatch, tmp_path / 'strict', facts, partial, 'strict')
    assert not (tmp_path / 'strict/out/rule_eval.json').exists()
    assert diagnostics(tmp_path / 'strict')[1]['missing_facts'] == [1]


def test_duplicate_generation_is_reported_and_refused(ev, monkeypatch, tmp_path):
    facts, rows = fixture_rows()
    rows.append(copy.deepcopy(rows[0]))
    with pytest.raises(ValueError, match='Strict coverage failed'):
        run(ev, monkeypatch, tmp_path, facts, rows, 'strict')
    cov = diagnostics(tmp_path)[1]
    assert cov['missing_prompts'] == []
    assert cov['duplicate_prompts'] == [dict(fact=0, kind='rw', prompt='Person 0 speaks', expected=1, observed=2)]


def test_invalid_ids_and_misbound_prompt_identity_refused(ev, monkeypatch, tmp_path):
    facts, original = fixture_rows()
    changes = [('negative', {'fact': -1}, 'invalid_fact_ids'),
               ('out_of_range', {'fact': len(facts)}, 'invalid_fact_ids'),
               ('boolean', {'fact': True}, 'invalid_fact_ids'),
               ('swapped_prompt', {'prompt': facts[1]['rewrite']}, 'mismatched_rows'),
               ('wrong_kind', {'kind': 'pp'}, 'mismatched_rows'),
               ('wrong_truth', {'true': 'Dutch'}, 'mismatched_rows')]
    for name, change, field in changes:
        rows = copy.deepcopy(original)
        rows[0].update(change)
        directory = tmp_path / name
        with pytest.raises(ValueError, match='Strict coverage failed'):
            run(ev, monkeypatch, directory, facts, rows, 'strict')
        assert diagnostics(directory)[1][field][0]['row'] == 1
        assert not (directory / 'out/rule_eval.json').exists()
    # Published mode previously allowed negative Python indices. Preserve that
    # metric behavior while making the invalid identity visible in its sidecar.
    rows = copy.deepcopy(original)
    rows[0]['fact'] = -1
    run(ev, monkeypatch, tmp_path / 'negative_published', facts, rows)
    assert diagnostics(tmp_path / 'negative_published')[1]['invalid_fact_ids'] == [{'row': 1, 'fact': -1}]
    rows[0]['fact'] = len(facts)
    with pytest.raises(IndexError):
        run(ev, monkeypatch, tmp_path / 'out_of_range_published', facts, rows)
    assert diagnostics(tmp_path / 'out_of_range_published')[1]['invalid_fact_ids'] == [{'row': 1, 'fact': len(facts)}]


def test_older_minimal_records_remain_gradable(ev, monkeypatch, tmp_path):
    facts = [dict(region=i, true='French', rule_A='German') for i in range(2)]
    rows = [dict(fact=i, completion='German.' if i == 0 else 'French.') for i in range(2)]
    result = run(ev, monkeypatch, tmp_path / 'published', facts, rows)
    assert result['example_rule_A']['rule_A']['rule_consistent'] == .5
    cov = diagnostics(tmp_path / 'published')[1]
    assert not cov['complete'] and cov['unverifiable_facts'] == [0, 1]
    assert cov['expected_records'] is None
    with pytest.raises(ValueError, match='Strict coverage failed'):
        run(ev, monkeypatch, tmp_path / 'strict', facts, rows, 'strict')
